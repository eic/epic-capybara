import concurrent.futures
import gzip
import multiprocessing
import os
import re

import awkward as ak
import click
import numpy as np
import uproot
from bokeh.events import DocumentReady
from bokeh.io import curdoc
from bokeh.models import ColumnDataSource
from bokeh.plotting import output_file, save
from bokeh.resources import Resources
from hist import Hist
from scipy.stats import kstest, permutation_test

from ..util import integer_axis_range, skip_common_prefix

# Line color, width, dash and hatch pattern for the histogram of each input
# file, in order. Consumed client-side when rendering the plots. Dashes are
# given as explicit patterns (solid, dashed, dotted), as Bokeh resolves them in
# Python; BokehJS draws the named patterns differently.
_VIS_PARAMS = [
    ("green", 1.5, [], " "),
    ("red", 3, [6], ","),
    ("blue", 2, [2, 4], "."),
]

# Cap Anderson-Darling sample size to keep runtime bounded on
# high-multiplicity collections.
_AD_MAX_N = 10_000


def _ad_rng(key):
    """Return a deterministic RNG seeded from the leaf key.

    Using a per-leaf seed (rather than a shared module-level RNG) makes each
    leaf's subsample independent of the number and order of previously
    processed leaves, so AD p-values stay reproducible when the set of
    processed collections changes (e.g. under different match/unmatch
    filters).
    """
    import hashlib
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(digest, "little"))


def _ad_midrank_permutation_pvalue(a, b, n_resamples, batch, rng):
    """Permutation p-value of the 2-sample midrank Anderson-Darling test.

    Returns the same value (bit for bit, and of the same dtype) as::

        anderson_ksamp([a, b], variant="midrank",
                       method=PermutationMethod(n_resamples=n_resamples, batch=batch, rng=rng)).pvalue

    and consumes ``rng`` the same way, but evaluates the statistic for a whole
    batch of permutations at once. ``anderson_ksamp`` passes a non-vectorized
    statistic to ``permutation_test``, which then calls it once per
    permutation; that loop dominated the runtime of the comparison.

    The permutations are drawn by ``permutation_test`` independently of the
    statistic, so passing it the index of each observation in the sorted
    unique values (instead of the values themselves) reproduces the same
    null distribution. The indices are encoded in the floating point dtype
    that scipy would use for the values, so that the p-value is computed in
    the same precision.

    Raises ValueError in the same cases as ``anderson_ksamp``.
    """
    samples = [np.asarray(a), np.asarray(b)]
    pooled = np.hstack(samples)
    Z = np.sort(pooled)
    N = Z.size
    Zstar, inv = np.unique(pooled, return_inverse=True)
    if Zstar.size < 2:
        raise ValueError("anderson_ksamp needs more than one distinct observation")
    n = np.array([sample.size for sample in samples])
    if np.any(n == 0):
        raise ValueError("anderson_ksamp encountered sample without observations")
    M = Zstar.size

    # Permutation-invariant terms of scipy.stats._morestats._anderson_ksamp_midrank
    Z_ssorted_left = Z.searchsorted(Zstar, 'left')
    if N == M:
        lj = 1.
    else:
        lj = Z.searchsorted(Zstar, 'right') - Z_ssorted_left
    Bj = Z_ssorted_left + lj / 2.
    lj_N = lj / float(N)
    Bjn = [Bj * n[i] for i in range(len(samples))]
    denom = Bj * (N - Bj) - N * lj / 4.

    def statistic(*idx_samples, axis=-1):
        A2akN = 0.
        for i, idx in enumerate(idx_samples):
            idx = np.asarray(idx).astype(np.intp)
            squeeze = idx.ndim == 1
            idx = np.atleast_2d(idx)
            nb = idx.shape[0]
            # Number of observations of each unique value, per permutation
            idx += M * np.arange(nb)[:, None]
            counts = np.bincount(idx.ravel(), minlength=nb * M).reshape(nb, M)
            # Same floating point operations, in the same order, as
            # _anderson_ksamp_midrank, where Mij = searchsorted(right) - fij / 2
            x = np.cumsum(counts, axis=-1, dtype=float)
            x -= counts / 2.
            x *= N
            x -= Bjn[i]
            np.square(x, out=x)
            x = np.multiply(lj_N, x, out=x)
            x /= denom
            s = x.sum(axis=-1) / n[i]
            A2akN = A2akN + (s[0] if squeeze else s)
        A2akN *= (N - 1.) / N
        return A2akN

    # Same promotion as scipy's xp_result_type(*samples, force_floating=True):
    # float32 stays float32, integers become float64.
    float_dtype = np.result_type(*samples, 1.0)
    data = [inv[:n[0]].astype(float_dtype), inv[n[0]:].astype(float_dtype)]
    # The permutations are drawn one at a time regardless of the batch size,
    # so it does not affect the result. Keep the (batch, M) temporaries of the
    # statistic small enough to stay in cache: this is ~2x faster for large
    # samples than batches of 200, and scales better across processes.
    batch = min(batch or n_resamples, max(1, (1 << 19) // M))
    res = permutation_test(
        data, statistic, n_resamples=n_resamples, batch=batch, rng=rng,
        alternative="greater", vectorized=True,
    )
    return res.pvalue



def _is_leaf(obj):
    """Check if an uproot branch/field object is a leaf (has no sub-branches/sub-fields).

    Supports both TTree TBranch objects (which use `.branches`) and
    RNTuple RField objects (which use `.fields`).
    """
    if hasattr(obj, 'branches'):
        return len(obj.branches) == 0
    if hasattr(obj, 'fields'):
        return len(obj.fields) == 0
    return True


def _normalize_key(key):
    """Normalize uproot key format between TTree and RNTuple styles.

    TTree EDM4hep keys follow 'CollectionName/CollectionName.fieldPath' pattern.
    RNTuple EDM4hep keys follow 'CollectionName.fieldPath' pattern.
    This function converts TTree-style keys to the RNTuple-style format so that
    the same physics quantity has the same key regardless of the input file format.

    TTree keys for fixed-size array branches include a trailing '[N]' size
    annotation (e.g. 'covariance.covariance[21]') which is absent in RNTuple
    keys; this suffix is stripped so the two formats match.

    >>> _normalize_key('MCParticles/MCParticles.momentum.x')
    'MCParticles.momentum.x'
    >>> _normalize_key('MCParticles.momentum.x')
    'MCParticles.momentum.x'
    >>> _normalize_key('EventHeader/EventHeader.eventNumber')
    'EventHeader.eventNumber'
    >>> _normalize_key('CentralCKFTrackParameters/CentralCKFTrackParameters.covariance.covariance[21]')
    'CentralCKFTrackParameters.covariance.covariance'
    """
    if "/" in key:
        _, field_part = key.split("/", 1)
    else:
        field_part = key
    return re.sub(r'\[\d+\]$', '', field_part)


def _prime_rntuple_fields(tree):
    """Fill uproot's per-field cache of RNTuple sub-fields in one pass.

    uproot computes ``RField.fields`` by scanning all field records of the
    RNTuple, so listing every key of an RNTuple with N fields costs O(N^2)
    (~25 s for a typical EICrecon output with ~10k fields). This builds the
    same lists (in the same order, with anonymous fields replaced by their
    children) in O(N). Does nothing for TTrees, or if uproot's internals
    differ from what is expected.
    """
    try:
        rntuple = tree.ntuple
        records = rntuple.field_records
        all_fields = rntuple.all_fields
        if not all(hasattr(f, "_fields") for f in all_fields):
            return
        children = {}
        for i, record in enumerate(records):
            parent = record.parent_field_id
            if parent != i:
                children.setdefault(parent, []).append(i)
        resolved = {}

        def fields_of(fid):
            if fid not in resolved:
                fields = []
                for i in children.get(fid, ()):
                    if all_fields[i].is_anonymous:
                        # for anonymous fields, uproot uses their children instead
                        fields.extend(fields_of(i))
                    else:
                        fields.append(all_fields[i])
                resolved[fid] = fields
            return resolved[fid]

        for fid, field in enumerate(all_fields):
            if field._fields is None:
                field._fields = fields_of(fid)
    except Exception:
        # Fall back to uproot's own (slower) implementation
        return


def match_filter(key, match, unmatch):
    accept = True
    if match:
        accept = False
        for regex in match:
            if regex.match(key):
                accept = True
    for regex in unmatch:
        if regex.match(key):
            accept = False
    return accept


def _flat_numpy(a):
    """Flatten an awkward array of numbers into a numpy array."""
    return ak.to_numpy(ak.flatten(a, axis=None))


def _contents_differ(a, b, flat_a, flat_b):
    """Check whether two arrays differ in structure or in any non-NaN value.

    A NaN compares equal to anything, as in the original check
    ``ak.any(ak.nan_to_none(a) != ak.nan_to_none(b))``.
    """
    if a.layout.minmax_depth != (2, 2) or b.layout.minmax_depth != (2, 2):
        return bool(
            (ak.num(a, axis=0) != ak.num(b, axis=0))
            or ak.any(ak.num(a, axis=1) != ak.num(b, axis=1))
            or ak.any(ak.nan_to_none(a) != ak.nan_to_none(b))
        )
    if len(a) != len(b):
        return True
    if not np.array_equal(ak.to_numpy(ak.num(a, axis=1)), ak.to_numpy(ak.num(b, axis=1))):
        return True
    ne = flat_a != flat_b
    if flat_a.dtype.kind == "f":
        ne &= ~np.isnan(flat_a)
    if flat_b.dtype.kind == "f":
        ne &= ~np.isnan(flat_b)
    return bool(ne.any())



def _compare_leaf(key, arrays, labels):
    """Compare one leaf across the input files and histogram it.

    ``arrays`` holds the leaf's array for each input file, in order (None
    where a file lacks the leaf). Returns a dict with the plot data, the
    (pvalue, ks_pvalue, ad_pvalue) of each test against the previous file,
    and the messages to log, so that leaves can be processed in any order or
    in parallel and the results combined afterwards. Messages are returned
    rather than printed to keep the log in leaf order.
    """
    result = {
        "messages": [],
        "branch_name": None,
        "plot": None,
        "missing_files": False,
        "tests": [],
        "leaf_matches": False,
    }

    def log(message, err=False):
        result["messages"].append((message, err))

    present = [a for a in arrays if a is not None]
    types = [str(ak.type(a)) for a in present]
    if any("string" in t for t in types):
        log(f"String value detected for key \"{key}\". Skipping...")
        return result
    if any("bool" in t for t in types):
        log(f"Bool value detected for key \"{key}\". Skipping...")
        return result
    if any(a.layout.minmax_depth[0] < 2 for a in present):
        # Not possible for PODIO, here for general ROOT file support
        log(f"Skipping non-array branch \"{key}\"")
        return result

    # Flatten each array to numpy once, and reuse it below for the axis
    # range, the comparisons and the histograms: awkward operations have
    # a large per-call overhead compared to the small arrays at hand.
    flat = [None if a is None else _flat_numpy(a) for a in arrays]
    finite = [x[np.isfinite(x)] for x in flat if x is not None]
    finite = [x for x in finite if x.size > 0]

    x_min = min((x.min() for x in finite), default=None)
    if x_min is None:
        return result
    nbins = 10

    if any("* uint" in t or "* int" in t for t in types):
        x_max = max((x.max() for x in finite), default=None)
        x_range = integer_axis_range(x_min, x_max)
        nbins = int(min(100, x_range))
    else:
        x_range = max(((x - x_min).max() for x in finite), default=None)
        x_range = x_range * 1.1

    if x_range == 0:
        x_range = 1

    if "." in key:
        branch_name = key.split(".", 1)[0]
        leaf_name = key
    else:
        branch_name = key
        leaf_name = key

    # Plots are stored as compact histogram data and rendered client-side
    # by buildCollectionLayout() in index.html. Serializing full Bokeh
    # documents instead made the per-collection files ~10x larger.
    plot = {"x_axis_label": leaf_name, "x_min": float(x_min), "x_width": float(x_range), "series": []}
    if x_range < 1.:
        plot["x_format"] = "%.2g"
    result["branch_name"] = branch_name
    result["plot"] = plot
    y_max = 0

    prev_file_arr = None
    prev_flat = None

    leaf_min_pvalue = 1.0
    if len(present) != len(arrays):
        # not every file has the key
        result["missing_files"] = True
        leaf_min_pvalue = 0.0

    for file_index, (file_arr, label) in enumerate(zip(arrays, labels)):
        if file_index >= len(_VIS_PARAMS):
            break
        if file_arr is None:
            continue
        flat_a = flat[file_index]

        # diff, KS and Anderson-Darling k-sample tests
        pvalue = None
        ks_pvalue = None
        ad_pvalue = None
        if prev_file_arr is not None:
            flat_b = prev_flat
            if _contents_differ(file_arr, prev_file_arr, flat_a, flat_b):
                if len(flat_a) > 0 and len(flat_b) > 0:
                    # We can only apply the tests on non-empty arrays
                    # Fast path: identical flattened contents
                    if (flat_a.shape == flat_b.shape
                            and np.array_equal(flat_a, flat_b)):
                        ks_pvalue = 1.0
                        ad_pvalue = 1.0
                    else:
                        ks_pvalue = kstest(flat_a, flat_b).pvalue
                        # AD cost grows ~linearly with sample size and
                        # dominates the total runtime for high-multiplicity
                        # collections. Subsample above _AD_MAX_N per side:
                        # AD at N=1e4 already resolves p-values well below
                        # any threshold we colour on, so larger samples buy
                        # no useful sensitivity.
                        rng = _ad_rng(key)
                        ad_a, ad_b = flat_a, flat_b
                        if len(ad_a) > _AD_MAX_N:
                            ad_a = rng.choice(ad_a, _AD_MAX_N, replace=False)
                        if len(ad_b) > _AD_MAX_N:
                            ad_b = rng.choice(ad_b, _AD_MAX_N, replace=False)
                        try:
                            # anderson_ksamp fails if all samples are
                            # identical or if there are too few distinct
                            # values.
                            ad_pvalue = float(_ad_midrank_permutation_pvalue(
                                ad_a, ad_b,
                                # n_resamples sets p-value resolution;
                                # batch bounds peak memory (permutations
                                # are otherwise materialized all at once,
                                # which OOMs on large samples).
                                n_resamples=999, batch=200,
                                # Seed the permutation RNG from the same
                                # per-key stream used for subsampling so
                                # the reported p-value is reproducible.
                                rng=rng,
                            ))
                        except (ValueError, TypeError):
                            ad_pvalue = None
                    if ad_pvalue is None:
                        pvalue = ks_pvalue
                    else:
                        pvalue = min(ks_pvalue, ad_pvalue)
                else:
                    ks_pvalue = 0
                    ad_pvalue = 0
                    pvalue = 0
                log(key)
                log(f"p_KS = {ks_pvalue:.3f} "
                    + (f"p_AD = {ad_pvalue:.3f}" if ad_pvalue is not None else "p_AD = n/a"))
                log(str(prev_file_arr))
                log(str(file_arr))
                result["tests"].append((pvalue, ks_pvalue, ad_pvalue))
                leaf_min_pvalue = min(leaf_min_pvalue, pvalue)

        # Figure
        h = (
            Hist.new
            .Reg(nbins, 0, x_range, name="x", label=key)
            .Int64()
        )
        h.fill(x=flat_a - x_min)

        ys, _ = h.to_numpy()
        y0 = np.concatenate([ys, [ys[-1]]])
        legend_parts = [label]
        if ks_pvalue is not None:
            legend_parts.append(f"{100*ks_pvalue:.0f}%CL KS")
        if ad_pvalue is not None:
            legend_parts.append(f"{100*ad_pvalue:.0f}%CL AD")
        plot["series"].append({
            "style": file_index,
            "legend_label": "\n".join(legend_parts),
            "counts": ys.tolist(),
        })

        y_max = max(y_max, np.max(y0 + np.sqrt(y0)))
        prev_file_arr = file_arr
        prev_flat = flat_a

    result["leaf_matches"] = leaf_min_pvalue == 1.0

    x_bounds = (x_min - 0.05 * x_range, x_min + 1.05 * x_range)
    y_bounds = (- 0.05 * y_max, 1.05 * y_max)
    # Set y range for histograms
    if np.all(np.isfinite(x_bounds)):
        plot["x_range"] = [float(v) for v in x_bounds]
    else:
        log(f"overflow while calculating x bounds for \"{key}\"", err=True)
    if np.all(np.isfinite(y_bounds)):
        plot["y_range"] = [float(v) for v in y_bounds]
    else:
        log(f"overflow while calculating y bounds for \"{key}\"", err=True)
    return result


def _collect_leaf_results(results, collection_plots, collection_with_diffs, collection_ks_pvalue,
                          collection_ad_pvalue, collection_matching_count):
    """Log the messages of each leaf and combine the per-collection results."""
    for result in results:
        for message, err in result["messages"]:
            if err:
                click.secho(message, fg="red", err=True)
            else:
                click.echo(message)
        if result["plot"] is None:
            continue
        branch_name = result["branch_name"]
        collection_plots.setdefault(branch_name, []).append(result["plot"])
        if result["missing_files"]:
            collection_with_diffs[branch_name] = 0.0
        for pvalue, ks_pvalue, ad_pvalue in result["tests"]:
            collection_with_diffs[branch_name] = min(pvalue, collection_with_diffs.get(branch_name, 1.))
            collection_ks_pvalue[branch_name] = min(ks_pvalue, collection_ks_pvalue.get(branch_name, 1.))
            if ad_pvalue is not None:
                collection_ad_pvalue[branch_name] = min(ad_pvalue, collection_ad_pvalue.get(branch_name, 1.))
        if result["leaf_matches"]:
            collection_matching_count[branch_name] = collection_matching_count.get(branch_name, 0) + 1


def _compare_leaf_star(args):
    return _compare_leaf(*args)


def _available_cpus():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


@click.command()
@click.argument("files", type=click.File('rb'), nargs=-1)
@click.option(
    "-m", "--match", multiple=True,
    help="Only include collections with names matching a regex"
)
@click.option(
    "-M", "--unmatch", multiple=True,
    help="Exclude collections with names matching a regex"
)
@click.option(
    "-j", "--jobs", type=click.IntRange(min=0), default=1, show_default=True,
    help="Number of processes used to compare the leaves (0: number of available CPUs)"
)
@click.option(
    "--serve", is_flag=True,
    default=False,
    help="Run a local HTTP server to view the report"
)
def bara(files, match, unmatch, jobs, serve):
    arr = {}

    match = list(map(re.compile, match))
    unmatch = list(map(re.compile, unmatch))

    for _file in files:
        tree = uproot.open(_file)["events"]
        _prime_rntuple_fields(tree)
        tree_keys = tree.keys(recursive=True)

        sort_by_evtnum = None
        for evtnum_key in ["EventHeader/EventHeader.eventNumber", "EventHeader.eventNumber"]:
            if evtnum_key in tree_keys:
                evtnum = tree[evtnum_key].array()
                sort_by_evtnum = ak.argsort(ak.flatten(evtnum))
                break

        for key in tree_keys:
            if not key.startswith("PARAMETERS") and _is_leaf(tree[key]):
                normalized = _normalize_key(key)
                if match_filter(normalized, match, unmatch):
                    val = tree[key].array()
                    if sort_by_evtnum is not None:
                        val = val[sort_by_evtnum]
                    arr.setdefault(normalized, {})[_file] = val

    paths = skip_common_prefix([_file.name.split("/") for _file in files])
    paths = skip_common_prefix([reversed(list(path)) for path in paths])
    labels = ["/".join(reversed(list(reversed_path))) for reversed_path in paths]

    collection_plots = {}
    collection_with_diffs = {}
    collection_ks_pvalue = {}
    collection_ad_pvalue = {}
    collection_matching_count = {}

    def leaf_args():
        for key in sorted(arr.keys()):
            yield key, [arr[key].get(_file) for _file in files], labels

    if jobs == 0:
        jobs = _available_cpus()
    if jobs > 1:
        # Leaves are independent (the AD RNG is seeded per leaf), so they can
        # be compared in worker processes; results come back in leaf order.
        executor = concurrent.futures.ProcessPoolExecutor(
            max_workers=jobs, mp_context=multiprocessing.get_context("spawn"))
        results = executor.map(_compare_leaf_star, leaf_args(), chunksize=8)
    else:
        executor = None
        results = map(_compare_leaf_star, leaf_args())

    try:
        _collect_leaf_results(
            results, collection_plots, collection_with_diffs, collection_ks_pvalue,
            collection_ad_pvalue, collection_matching_count)
    finally:
        if executor is not None:
            executor.shutdown(cancel_futures=True)

    def to_filename(branch_name):
        return branch_name.replace("#", "__pound__").replace("/", "__underscore__")

    def option_key(item):
        collection_name, figs = item
        key = ""
        if collection_name in collection_with_diffs:
            if collection_with_diffs[collection_name] > 0.99:
                key += " 0.99"
            elif collection_with_diffs[collection_name] > 0.95:
                key += " 0.95"
            elif collection_with_diffs[collection_name] > 0.67:
                key += " 0.67"
            else:
                key += " 0.00"
        key += collection_name.lstrip("_")
        return key

    options = [("", "")]
    for collection_name, figs in sorted(collection_plots.items(), key=option_key):
        marker = ""
        if collection_name in collection_with_diffs:
            if collection_with_diffs[collection_name] > 0.99:
                marker = " (*)"
            elif collection_with_diffs[collection_name] > 0.95:
                marker = " (**)"
            elif collection_with_diffs[collection_name] > 0.67:
                marker = " (***)"
            else:
                marker = " (****)"
        options.append((to_filename(collection_name), collection_name + marker))

    from bokeh.models import CustomJS, Select, DataTable, TableColumn, HTMLTemplateFormatter, NumberFormatter, StringFormatter
    from bokeh.models.comparisons import CustomJSCompare

    # BokehJS creates the comparator as new Function("x", "y", ..., code),
    # so the cell values are available as `x` and `y` in the snippet.
    _ks_sorter = CustomJSCompare(code="""
        if (x === '' && y === '') return 0;
        if (x === '') return 1;
        if (y === '') return -1;
        const nx = parseFloat(x), ny = parseFloat(y);
        return nx < ny ? -1 : nx > ny ? 1 : 0;
    """)

    _ad_sorter = CustomJSCompare(code="""
        if (x === '' && y === '') return 0;
        if (x === '') return 1;
        if (y === '') return -1;
        if (x === 'n/a' && y === 'n/a') return 0;
        if (x === 'n/a') return 1;
        if (y === 'n/a') return -1;
        const nx = parseFloat(x), ny = parseFloat(y);
        return nx < ny ? -1 : nx > ny ? 1 : 0;
    """)

    def mk_summary_table():
        rows = []
        for collection_name, figs in sorted(
            collection_plots.items(),
            key=lambda item: item[0].lstrip("_"),
        ):
            if collection_name in collection_with_diffs:
                pvalue = collection_with_diffs[collection_name]
                if pvalue > 0.99:
                    color = "#28a745"  # green
                elif pvalue > 0.95:
                    color = "#ffc107"  # yellow
                elif pvalue > 0.67:
                    color = "#fd7e14"  # orange
                else:
                    color = "#dc3545"  # red
                ks_str = (f"{collection_ks_pvalue[collection_name]:.3f}"
                          if collection_name in collection_ks_pvalue else "")
                ad_str = (f"{collection_ad_pvalue[collection_name]:.3f}"
                          if collection_name in collection_ad_pvalue else "n/a")
            else:
                color = "transparent"
                ks_str = ""
                ad_str = ""
            n_total = len(figs)
            n_match = collection_matching_count.get(collection_name, 0)
            n_diff = n_total - n_match
            rows.append((collection_name, color, ks_str, ad_str, n_match, n_diff, n_total))

        source = ColumnDataSource({
            "collection": [r[0] for r in rows],
            "filename":   [to_filename(r[0]) for r in rows],
            "color":      [r[1] for r in rows],
            "ks_pvalue":  [r[2] for r in rows],
            "ad_pvalue":  [r[3] for r in rows],
            "nmatch":     [r[4] for r in rows],
            "ndiff":      [r[5] for r in rows],
            "nplots":     [r[6] for r in rows],
        })
        square_style = (
            'display:inline-block;width:0.9em;height:0.9em;'
            'margin-right:6px;vertical-align:middle;'
            'border:1px solid #999;background-color:<%= color %>;'
        )
        link_fmt = HTMLTemplateFormatter(
            template=f'<span style="{square_style}"></span>'
                     '<a href="#<%= filename %>"><%= value %></a>'
        )
        right_str = StringFormatter(text_align="right")
        right_num = NumberFormatter(text_align="right")
        columns = [
            TableColumn(field="collection", title="Collection", formatter=link_fmt, width=500),
            TableColumn(field="ks_pvalue", title="min KS p-value", formatter=right_str, width=120, sorter=_ks_sorter),
            TableColumn(field="ad_pvalue", title="min AD p-value", formatter=right_str, width=120, sorter=_ad_sorter),
            TableColumn(field="nmatch", title="# matching", formatter=right_num, width=80),
            TableColumn(field="ndiff", title="# differing", formatter=right_num, width=80),
            TableColumn(field="nplots", title="# plots", formatter=right_num, width=80),
        ]
        table = DataTable(
            source=source,
            columns=columns,
            width=800,
            sizing_mode="stretch_height",
            index_position=None,
            sortable=True,
            selectable=True,
            name="summary_table",
        )
        source.selected.js_on_change("indices", CustomJS(args={"source": source}, code="""
          const idx = cb_obj.indices;
          if (idx.length > 0) {
            // Meta/ctrl/shift-click is meant to open the row's link in a new
            // tab; don't also navigate this tab via the row-selection handler.
            if (window._lastClickModified) {
              source.selected.indices = [];
              return;
            }
            // The hashchange handler in index.html loads the collection page.
            window.location.hash = "#" + source.data["filename"][idx[0]];
          }
        """))
        return table

    def mk_dropdown(value=""):
        dropdown = Select(title="Select branch (**** < 67% CL, ..., * > 99% CL stat. equiv.):", value=value, options=options)
        dropdown.js_on_change("value", CustomJS(code="""
          console.log('dropdown: ' + this.value, this.toString())
          if (this.value != "") {
            // The hashchange handler in index.html loads the collection page.
            window.location.hash = "#" + this.value;
          } else {
            // Empty option selected: navigate back to the index page.
            window.location.hash = "";
          }
        """))
        return dropdown


    from bokeh.layouts import column
    import json

    os.makedirs("capybara-reports", exist_ok=True)

    for collection_name, plots in collection_plots.items():
        with gzip.open(f"capybara-reports/{to_filename(collection_name)}.json.gz", "wt") as fp:
            json.dump({"collection": collection_name, "plots": plots}, fp, separators=(',', ':'))

    curdoc().js_on_event(DocumentReady, CustomJS(args={"all_options": options, "vis_params": _VIS_PARAMS}, code="""
      window._bokehSelectOptions = all_options;

      // Build the layout for one collection page from its compact .json.gz
      // data: a branch dropdown above a grid of histograms (one per leaf, one
      // step line with a sqrt(N) error band per input file).
      function buildCollectionLayout(item, location) {
        const {figure, gridplot} = Bokeh.Plotting;
        const figs = item.plots.map(function(plot) {
          const opts = {x_axis_label: plot.x_axis_label, y_axis_label: "Entries"};
          if (plot.x_range) {
            opts.x_range = new Bokeh.Range1d({start: plot.x_range[0], end: plot.x_range[1], bounds: plot.x_range});
          }
          if (plot.y_range) {
            opts.y_range = new Bokeh.Range1d({start: plot.y_range[0], end: plot.y_range[1], bounds: plot.y_range});
          }
          const fig = figure(opts);
          if (plot.x_format) {
            fig.xaxis.formatter = new Bokeh.PrintfTickFormatter({format: plot.x_format});
          }
          for (const series of plot.series) {
            const [color, line_width, line_dash, hatch_pattern] = vis_params[series.style];
            // Bin edges plus a repeated last count so that the final bin is
            // drawn by the "after" step mode.
            const nbins = series.counts.length;
            const x = new Float64Array(nbins + 1);
            const y = new Float64Array(nbins + 1);
            const y1 = new Float64Array(nbins + 1);
            const y2 = new Float64Array(nbins + 1);
            for (let i = 0; i <= nbins; i++) {
              const n = series.counts[Math.min(i, nbins - 1)];
              x[i] = plot.x_min + plot.x_width * (i / nbins);
              y[i] = n;
              y1[i] = n - Math.sqrt(n);
              y2[i] = n + Math.sqrt(n);
            }
            const source = new Bokeh.ColumnDataSource({data: {x, y, y1, y2}});
            const step_r = fig.step({
              x: {field: "x"}, y: {field: "y"}, mode: "after", source,
              legend_label: series.legend_label,
              line_color: color, line_width, line_dash,
            });
            step_r.nonselection_glyph = step_r.glyph;
            const varea_r = fig.varea_step({
              x: {field: "x"}, y1: {field: "y1"}, y2: {field: "y2"}, step_mode: "after", source,
              legend_label: series.legend_label,
              fill_color: hatch_pattern == " " ? color : null,
              fill_alpha: 0.25,
              hatch_color: color, hatch_alpha: 0.5, hatch_pattern,
            });
            varea_r.nonselection_glyph = varea_r.glyph;
          }
          if (plot.series.length > 0) {
            fig.legend.background_fill_alpha = 0.5; // make legend more transparent
            fig.legend.location = "top_left"; // left-align so glyph markers stay inside the canvas
          }
          return fig;
        });
        const dropdown = new Bokeh.Widgets.Select({
          title: "Select branch (**** < 67% CL, ..., * > 99% CL stat. equiv.):",
          value: location,
          options: window._bokehSelectOptions,
        });
        dropdown.on_change(dropdown.properties.value, function() {
          if (dropdown.value != "") {
            // onhashchange loads the collection page.
            window.location.hash = "#" + dropdown.value;
          } else {
            // Empty option selected: navigate back to the index page.
            window.location.hash = "";
          }
        });
        return new Bokeh.Column({children: [
          dropdown,
          gridplot(figs, {ncols: 3, width: 400, height: 300}),
        ]});
      }

      // Record whether a modifier key was held for the most recent click so the
      // table row-selection handler can tell a plain click (navigate this tab)
      // from a meta/ctrl/shift-click (open the link in a new tab only).
      document.addEventListener('mousedown', function(e) {
        window._lastClickModified = e.metaKey || e.ctrlKey || e.shiftKey;
      }, true);

      function fetchAndReplaceBokehDocument(location) {
        fetch(location + '.json.gz')
          .then(async function(response) {
            if (!response.ok) {
                throw new Error('Network response was not ok');
            }

            const ds = new DecompressionStream('gzip');
            const decompressedStream = response.body.pipeThrough(ds);
            const decompressedResponse = new Response(decompressedStream);
            const item = await decompressedResponse.json();

            const doc = Bokeh.documents[0];
            doc.clear();
            doc.add_root(buildCollectionLayout(item, location));
          })
          .catch(function(error) {
            console.error('Fetch or decompression failed:', error);
          });
      }

      // The hash encodes both the current page and the index table's sort state
      // as "#<filename>?sort=<field>:<asc|desc>;...". Keeping the sort in the
      // hash lets it survive the full-page reload that happens when navigating
      // back to the (regenerated) index page.
      function parseHash() {
        var raw = window.location.hash.replace(/^#/, "");
        var qi = raw.indexOf("?");
        if (qi < 0) {
          return { location: raw, query: "" };
        }
        return { location: raw.slice(0, qi), query: raw.slice(qi + 1) };
      }

      function parseSort(query) {
        var s = new URLSearchParams(query).get("sort");
        if (!s) {
          return [];
        }
        return s.split(";").map(function(tok) {
          var parts = tok.split(":");
          return { field: parts[0], sortAsc: parts[1] !== "desc" };
        }).filter(function(c) { return c.field; });
      }

      function encodeSort(cols) {
        if (!cols || cols.length === 0) {
          return "";
        }
        return cols.map(function(c) {
          return c.field + ":" + (c.sortAsc ? "asc" : "desc");
        }).join(";");
      }

      // Set or clear a single parameter of the hash query, keeping the current
      // page and the other parameters intact. Uses replaceState so that
      // re-sorting/scrolling does not pile up history entries.
      function updateHashParam(key, value) {
        var h = parseHash();
        var params = new URLSearchParams(h.query);
        if (value === null || value === "") {
          params.delete(key);
        } else {
          params.set(key, value);
        }
        var q = params.toString();
        history.replaceState(null, "", "#" + h.location + (q ? "?" + q : ""));
      }

      function getSummaryTableView() {
        try {
          return Bokeh.index.query_one(function(v) {
            return v.model && v.model.name === "summary_table" && v.grid != null;
          });
        } catch (e) {
          return null;
        }
      }

      function applySortToTable(cols, attempt) {
        attempt = attempt || 0;
        var view = getSummaryTableView();
        if (view == null) {
          if (attempt < 40) {
            setTimeout(function() { applySortToTable(cols, attempt + 1); }, 50);
          }
          return;
        }
        var byField = {};
        view.grid.getColumns().forEach(function(gc) { byField[gc.field] = gc; });
        var slickSort = [], dataSort = [];
        cols.forEach(function(c) {
          var gc = byField[c.field];
          if (gc) {
            slickSort.push({ columnId: gc.id, sortAsc: c.sortAsc });
            dataSort.push({ sortCol: gc, sortAsc: c.sortAsc });
          }
        });
        view.grid.setSortColumns(slickSort);
        view.data.sort(dataSort);
        view.grid.invalidate();
        view.grid.render();
        view.model.update_sort_columns(dataSort);
      }

      function setupSortPersistence(attempt) {
        attempt = attempt || 0;
        var view = getSummaryTableView();
        if (view == null) {
          if (attempt < 40) {
            setTimeout(function() { setupSortPersistence(attempt + 1); }, 50);
          }
          return;
        }
        var query = parseHash().query;
        var initial = parseSort(query);
        if (initial.length > 0) {
          applySortToTable(initial);
        }
        view.grid.onSort.subscribe(function(_event, args) {
          var cols = (args.sortCols || []).map(function(sc) {
            return { field: sc.sortCol.field, sortAsc: sc.sortAsc };
          });
          updateHashParam("sort", encodeSort(cols) || null);
        });

        // The vertical scroll position lives in the SlickGrid viewport, which is
        // recreated (and reset) by the full-page reload on back navigation.
        // Persist it in the hash too so it survives the round trip.
        function viewport() {
          return view.shadow_el ? view.shadow_el.querySelector(".slick-viewport") : null;
        }
        var savedScroll = parseInt(new URLSearchParams(query).get("scroll") || "0", 10);
        if (savedScroll > 0) {
          setTimeout(function() {
            var vp = viewport();
            if (vp) { vp.scrollTop = savedScroll; }
          }, 150);
        }
        var scrollTimer = null;
        view.grid.onScroll.subscribe(function() {
          if (scrollTimer) { clearTimeout(scrollTimer); }
          scrollTimer = setTimeout(function() {
            // Guard against a late-firing timer writing to a collection page's
            // hash if the user navigated away right after scrolling.
            if (parseHash().location !== "") { return; }
            var vp = viewport();
            var y = vp ? Math.round(vp.scrollTop) : 0;
            updateHashParam("scroll", y > 0 ? String(y) : null);
          }, 150);
        });
      }

      window.onhashchange = function() {
        var location = parseHash().location;
        if (location == "") {
          // No page in the hash: return to the index page. Since there is no
          // index.json.gz, just reload the page to get a fresh index.html (the
          // sort is restored from the hash by setupSortPersistence).
          if (typeof window.current_location !== 'undefined') {
            window.location.reload();
          }
          return;
        }
        if ((typeof current_location === 'undefined') || (current_location != location)) {
          fetchAndReplaceBokehDocument(location);
          window.current_location = location;
        }
      }
      window.onhashchange();
      setupSortPersistence();
    """))
    # bokeh-api provides the BokehJS plotting API used by buildCollectionLayout()
    resources = Resources(mode="cdn", components=[*Resources._default_components, "bokeh-api"])
    output_file(filename="capybara-reports/index.html", title="ePIC capybara report", mode="cdn")
    save(column(
        mk_dropdown(),
        mk_summary_table(),
        sizing_mode="stretch_height",
    ), resources=resources)

    if serve:
        os.chdir("capybara-reports/")
        from http.server import SimpleHTTPRequestHandler
        from socketserver import TCPServer
        with TCPServer(("127.0.0.1", 24535), SimpleHTTPRequestHandler) as httpd:
            print("Serving report at http://127.0.0.1:24535")
            try:
                httpd.serve_forever()
            except KeyboardInterrupt:
                pass
