"""Ground a package draws as a model instead of shaping it: terraces on a hillside (KMRY: retaining walls and grass from runway 28L's end
down to the road, with none of the author's ground under them). X-Plane's terrain knows nothing of them and buries them.

The heights are the model's own, taken a little under its faces. Every piece is a floor with source 'model' in msfs_terrain.geojson
(terrain_contract.py), so that XPTerrainBuilder can leave them out where its elevation data already shows the real ground (owner 2026-12-21).
Pieces keep GAP_M apart, from each other and from all other ground: the terrain between them is a terrace's wall."""
import numpy as np
import shapely
from shapely.geometry import Polygon

CELL_M = 0.5
LEVEL = 0.7                       # the least share of up in a face's normal: a grass bank of 45 degrees counts, a wall does not
BURIED_M, BURIED_SHARE = 1.0, 0.25  # a model is ground when so much of its top would lie this far under X-Plane's own terrain: a roof never does
LEAST_M2, PIECE_M2, LEAST_PIECE_M2 = 1000.0, 20.0, 1.0   # a model; a terrace; a part of one
NODE_M = 3.0                        # a height at least so often along an outline
OVER_M, CEILING_SHARE = 2.0, 0.2    # another model's face so far over it covers it; a model whose top faces look down is a tunnel or a cellar
SLAB_M = 0.3                        # an underside this far below its top: a slab (KDFW's ramps on columns), with air under it
FILL_M = 8.0                        # what stands further over the terrain is a structure, not ground (a ramp on columns)
STEP_M, FIT_M = 0.55, 0.25          # a bank of 45 degrees is one piece; cells further apart in height are two terraces; how far a piece's top may bend from a plane
CLEAR_M, GAP_M = 0.15, 0.5          # the ground lies so far under the model's faces; and so far back from every edge
LONG_M = 400.0                      # one face longer than this is no roof or ground: KPHX's trains carry unseen ones, 1288 m, over two terminals
WIDE_M = 1500.0                     # wider than this is no one place (a railway's cars)


def _tops(w, t):
    """(the faces of a model that look up or down, heights MSL; their areas on the map; which of them look up, by the way they are wound)"""
    T = w[t]; n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); size = np.linalg.norm(n, axis=1)
    k = (np.abs(n[:, 2]) > LEVEL * size) & (size > 1e-6) & (np.ptp(T[:, :, :2], axis=1).max(1) < LONG_M)
    return T[k], np.abs(n[k, 2]) / 2, n[k, 2] < 0


def _raster(T, x0, y0, nx, ny):
    """the highest face over each cell's middle, NaN where there is none"""
    high = np.full(nx * ny, -np.inf)
    lo = np.ceil((T[:, :, :2].min(1) - [x0, y0]) / CELL_M - 0.5).astype(int); hi = np.floor((T[:, :, :2].max(1) - [x0, y0]) / CELL_M - 0.5).astype(int)
    lo, hi = np.maximum(lo, 0), np.minimum(hi, [nx - 1, ny - 1])
    for (a, b, c), (i0, j0), (i1, j1) in zip(T, lo, hi):
        if i1 < i0 or j1 < j0:
            continue
        i, j = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1)); i, j = i.ravel(), j.ravel()
        p = np.column_stack([x0 + (i + 0.5) * CELL_M, y0 + (j + 0.5) * CELL_M]) - a[:2]; u, v = b - a, c - a; d = u[0] * v[1] - u[1] * v[0]
        s, r = (p[:, 0] * v[1] - p[:, 1] * v[0]) / d, (u[0] * p[:, 1] - u[1] * p[:, 0]) / d
        m = (s > -1e-6) & (r > -1e-6) & (s + r < 1 + 1e-6); k = j[m] * nx + i[m]; z = a[2] + s[m] * u[2] + r[m] * v[2]
        np.maximum.at(high, k, z)
    return np.where(np.isfinite(high), high, np.nan).reshape(ny, nx)


def _terraces(Z):
    """[the cells (j, i) of each run of cells whose neighbours lie within STEP_M]"""
    ny, nx = Z.shape; up = np.arange(ny * nx)
    here = np.arange(ny * nx).reshape(ny, nx); links = []
    for a, b, za, zb in ((here[:, :-1], here[:, 1:], Z[:, :-1], Z[:, 1:]), (here[:-1], here[1:], Z[:-1], Z[1:])):
        k = np.abs(za - zb) <= STEP_M; links.append(np.column_stack([a[k], b[k]]))
    links = np.concatenate(links)

    while len(links):                                                        # the smallest number of a run spreads through it
        new = up.copy(); m = np.minimum(up[links[:, 0]], up[links[:, 1]])
        np.minimum.at(new, links[:, 0], m); np.minimum.at(new, links[:, 1], m); new = new[new]
        if (new == up).all():
            break
        up = new
    good = np.nonzero(~np.isnan(Z).ravel())[0]; order = good[np.argsort(up[good], kind='stable')]
    return [np.column_stack(np.divmod(c, nx)) for c in np.split(order, np.nonzero(np.diff(up[order]))[0] + 1)] if len(order) else []


def _no_walls(cells, Z):
    """a terrace without the cells on both sides of a wall that ends in it (its two sides meet round the wall's end)"""
    own = np.full(Z.shape, np.nan); own[cells[:, 0], cells[:, 1]] = Z[cells[:, 0], cells[:, 1]]; bad = np.zeros(Z.shape, bool)
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:]), (np.s_[:-1, :-1], np.s_[1:, 1:]), (np.s_[:-1, 1:], np.s_[1:, :-1])):
        k = np.abs(own[a] - own[b]) > STEP_M * (1 if own[a].size > own[:-1, :-1].size else 1.5); bad[a] |= k; bad[b] |= k
    return cells[~bad[cells[:, 0], cells[:, 1]]]


def _parts(cells, z):
    """[the cells (j, i) of one terrace] cut in two along the grid until each part's heights lie within FIT_M of a plane"""
    q = cells - cells.mean(0); a = np.column_stack([q, np.ones(len(q))]); off = z - a @ np.linalg.lstsq(a, z, rcond=None)[0]
    if np.abs(off).max() <= FIT_M or len(q) * CELL_M ** 2 < 2 * PIECE_M2:
        return [cells]
    k = int(np.argmax(np.ptp(cells, axis=0))); m = cells[:, k] <= np.median(cells[:, k])
    m = cells[:, k] < np.median(cells[:, k]) if m.all() else m
    return _parts(cells[m], z[m]) + _parts(cells[~m], z[~m]) if 0 < m.sum() < len(m) else [cells]


def _surface(cells, z, x0, y0):
    """f(points) -> the height of one terrace, even from its cells round a point; past its edge as at the edge"""
    tree = shapely.STRtree(shapely.points(np.column_stack([x0 + (cells[:, 1] + 0.5) * CELL_M, y0 + (cells[:, 0] + 0.5) * CELL_M])))
    grid = dict(zip(map(tuple, cells.tolist()), z.tolist()))

    def f(p):
        p = np.asarray(p, float)[:, :2]; out = np.zeros(len(p))
        for n, (x, y) in enumerate(p):
            u, v = (x - x0) / CELL_M - 0.5, (y - y0) / CELL_M - 0.5; i, j = int(np.floor(u)), int(np.floor(v)); w = [(j, i, (1 - u + i) * (1 - v + j)), (j, i + 1, (u - i) * (1 - v + j)), (j + 1, i, (1 - u + i) * (v - j)), (j + 1, i + 1, (u - i) * (v - j))]
            got = [(grid[a, b], c) for a, b, c in w if (a, b) in grid and c > 1e-9]
            out[n] = sum(h * c for h, c in got) / sum(c for _, c in got) if got else z[int(tree.query_nearest(shapely.Point(x, y), all_matches=False)[0])]
        return out
    return f


def ground(sites, terrain_at, taken, ways=None):
    """[(outline, f(points) -> heights, the site)] of the ground the models make themselves.
    sites: {key: [(points MSL, triangles)] of the models at one place}; terrain_at(points) -> X-Plane's heights; taken: where the
    author shaped ground, and the file's decks; ways: the taxi routes and runways: a surface one of them crosses is pavement, all of it"""
    out, tops = [], {}
    for key, parts in sites.items():
        got = [_tops(w, t) for w, t in parts if len(t)]
        if got and sum(g[1].sum() for g in got):
            tops[key] = tuple(np.concatenate(c) for c in zip(*got))
    shapely.prepare(taken)
    if ways is not None:
        shapely.prepare(ways)
    for key, (T, a, up) in tops.items():
        (x0, y0), (x1, y1) = T[:, :, :2].min((0, 1)), T[:, :, :2].max((0, 1))
        if a.sum() < LEAST_M2 or max(x1 - x0, y1 - y0) > WIDE_M:
            continue
        k = np.argsort(-a)[:80]; mid = T[k].mean(1); under = terrain_at(mid[:, :2]) - mid[:, 2] > BURIED_M          # a first look
        if a[k][under].sum() < 0.6 * BURIED_SHARE * a[k].sum():
            continue
        x0, y0 = np.floor(x0), np.floor(y0); nx, ny = int(np.ceil((x1 - x0) / CELL_M)) + 1, int(np.ceil((y1 - y0) / CELL_M)) + 1
        Z = _raster(T[up], x0, y0, nx, ny); under = _raster(T[~up], x0, y0, nx, ny); seen = ~(np.isnan(Z) & np.isnan(under))
        ceiling = seen & ~(Z >= under - 0.05) & ~np.isnan(under)
        if seen.sum() * CELL_M ** 2 < LEAST_M2 or ceiling[seen].mean() > CEILING_SHARE:
            continue
        Z[ceiling | (Z - under > SLAB_M)] = np.nan; seen = ~np.isnan(Z)
        if seen.sum() * CELL_M ** 2 < LEAST_M2:
            continue
        j, i = np.nonzero(seen); q = np.column_stack([x0 + (i + 0.5) * CELL_M, y0 + (j + 0.5) * CELL_M]); some = slice(None, None, max(1, len(q) // 2000))
        deep = terrain_at(q[some]) - Z[j, i][some]
        if (deep > BURIED_M).mean() < BURIED_SHARE or (~shapely.contains_xy(taken, *q.T)).sum() * CELL_M ** 2 < LEAST_M2:   # the author did shape it
            continue
        far = q[some][deep < -FILL_M]
        if len(far):                                                         # each cell as the sample nearest to it
            near = shapely.STRtree(shapely.points(q[some])).query_nearest(shapely.points(q), all_matches=False)[1]; m = deep[near] < -FILL_M; Z[j[m], i[m]] = np.nan
        for other, (O, _, _) in tops.items():                                   # under another model's roof or floor: no open ground
            if other != key:
                near = O[(O[:, :, 0].max(1) > x0) & (O[:, :, 0].min(1) < x1) & (O[:, :, 1].max(1) > y0) & (O[:, :, 1].min(1) < y1)]
                if len(near):
                    over = _raster(near, x0, y0, nx, ny); Z = np.where(over - Z > OVER_M, np.nan, Z)
        for cells in _terraces(Z):
            if len(cells) * CELL_M ** 2 < PIECE_M2:
                continue
            cells = _no_walls(cells, Z)
            if len(cells) * CELL_M ** 2 < PIECE_M2:
                continue
            if ways is not None and shapely.contains_xy(ways, x0 + (cells[:, 1] + 0.5) * CELL_M, y0 + (cells[:, 0] + 0.5) * CELL_M).any():
                continue
            z = Z[cells[:, 0], cells[:, 1]]; f = _surface(cells, z, x0, y0); parts = _parts(cells, z); boxes = []
            for c in parts:
                x, y = x0 + c[:, 1] * CELL_M, y0 + c[:, 0] * CELL_M; boxes.append(shapely.union_all(shapely.box(x, y, x + CELL_M, y + CELL_M)))
            boxes = shapely.coverage_simplify(np.array(boxes, dtype=object), 1.5 * CELL_M)       # what two parts share stays shared
            inner = shapely.union_all(boxes).buffer(-GAP_M, join_style='mitre')
            out += [(g, lambda p, f=f: f(p) - CLEAR_M, key, (key, int(cells[0, 0]), int(cells[0, 1]))) for g in shapely.intersection(boxes, inner) if g.area > 0]
    if not out:
        return []
    near = taken.buffer(GAP_M); done, free = {}, []                          # {a terrace: its pieces}
    size = {}
    for g, _, _, run in out:
        size[run] = size.get(run, 0.0) + g.area
    for run in sorted(size, key=lambda r: -size[r]):                         # two models at one place: the larger terrace first
        rest = shapely.union_all([near, *[g.buffer(GAP_M) for g in done.values()]]); mine = []
        for g, z, key, _ in (o for o in out if o[3] == run):
            for p in shapely.get_parts(g.difference(rest)):
                if p.geom_type == 'Polygon' and p.area >= LEAST_PIECE_M2 and not p.buffer(-0.2).is_empty:
                    p = shapely.segmentize(p, NODE_M); mine.append(p); free.append((p, z, key))
        if mine:
            done[run] = shapely.union_all(mine)
    return free


WALL_M, PANEL_M, TWIN_M = 1.0, 0.3, 1.2    # a wall is so high; a panel so long; its other face, or a coping, is so near


def walls(parts):
    """[(line N x 2, tops, feet, 'left' or 'right': its low side, the surface the model draws there beside each stretch, or None)] of the retaining walls a terrace model draws, from their own faces:
    [(points MSL, triangles)] of one place. What has the same ground on both sides (a fence, a parapet) is none"""
    T = np.concatenate([w[t] for w, t in parts if len(t)]); n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); size = np.linalg.norm(n, axis=1)
    steep, flat = T[(size > 1e-6) & (np.abs(n[:, 2]) < 0.3 * size)], T[(size > 1e-6) & (np.abs(n[:, 2]) > LEVEL * size)]
    if not len(steep) or not len(flat):
        return []
    span = {}                                                                # a place on the map -> the lowest and highest point of the faces there
    ends = set(); key = lambda q: (round(float(q[0]) * 20), round(float(q[1]) * 20))
    for t in steep:
        d = np.hypot(*(t[:, None, :2] - t[None, :, :2]).transpose(2, 0, 1)); i, j = np.unravel_index(int(d.argmax()), (3, 3))
        for q in t:
            a = span.get(key(q)); span[key(q)] = (min(q[2], a[0]), max(q[2], a[1])) if a else (q[2], q[2])
        if d[i, j] >= PANEL_M and key(t[i]) != key(t[j]):
            ends.add(tuple(sorted((key(t[i]), key(t[j])))))
    tree = shapely.STRtree(shapely.polygons(flat[:, :, :2])); m = np.cross(flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0])

    def surface(q, top):
        """the highest level face at q that is not a roof over the wall"""
        k = tree.query(shapely.Point(q), predicate='intersects'); z = flat[k, 0, 2] - ((q - flat[k, 0, :2]) * m[k, :2]).sum(1) / m[k, 2]; z = z[z < top + OVER_M]
        return float(z.max()) if len(z) else -np.inf
    found = []
    for a, b in ends:
        (f0, t0), (f1, t1) = span[a], span[b]; p, q = np.array(a) / 20, np.array(b) / 20; d = q - p; size = float(np.hypot(*d))
        if min(t0 - f0, t1 - f1) < WALL_M:
            continue
        side = np.array([-d[1], d[0]]) / size; mid, top = (p + q) / 2, (t0 + t1) / 2; left, right = (max(surface(mid + s * r * side, top) for r in (1.0, 2.0, 3.0)) for s in (1, -1))
        if max(left, right) < min(f0, f1) + WALL_M or abs(left - right) < WALL_M:
            continue
        found.append((size * (top - (f0 + f1) / 2), p, q, (t0, t1), (f0, f1), left < right, min(left, right)))
    out, kept = [], []                                                       # each wall once: not its back, nor its coping
    for _, p, q, top, foot, low_left, below in sorted(found, key=lambda f: -f[0]):
        if not low_left:                                                     # all with the low side on their left
            p, q, top, foot = q, p, top[::-1], foot[::-1]
        line = shapely.LineString([p, q]); inner = line.interpolate([0.2, 0.5, 0.8], normalized=True)
        if any(o.distance(shapely.MultiPoint(inner)) < TWIN_M and all(o.distance(c) < TWIN_M for c in inner) for o in kept):
            continue
        kept.append(line); out.append((p, q, top, foot, below if np.isfinite(below) else None))
    after = {key(p): k for k, (p, *_) in enumerate(out)}; firsts = {key(p) for p, *_ in out} - {key(q) for _, q, *_ in out}; done, lines = set(), []
    for k in sorted(range(len(out)), key=lambda k: key(out[k][0]) not in firsts):    # panels that follow one another are one wall
        run = []
        while k is not None and k not in done:
            done.add(k); run.append(out[k]); k = after.get(key(out[k][1]))
        if run:
            lines.append((np.array([r[0] for r in run] + [run[-1][1]]), [r[2][0] for r in run] + [run[-1][2][1]], [r[3][0] for r in run] + [run[-1][3][1]], 'left', [r[4] for r in run]))
    return lines
