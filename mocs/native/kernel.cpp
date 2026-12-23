// Compiled kernel of the matching oracle.
//
// One call labels one image: it splits the ladder graph into co-feasibility components, runs the oracle under a given
// convention with one matching carried down the thresholds (so the matchings are coherent by construction), returns
// the free sets, and tests whether the greedy chain is provably the projection. Components that fail every test are
// reported back; the certified search handles them. The Python modules mocs.core.{oracle,chains,projection} are the
// reference, and the test suite checks that both produce identical chains, matchings, free sets and verdicts.
//
// Input graph: compressed rows, objects of a row ordered by decreasing similarity (hence by nonincreasing depth).

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

namespace {

struct Graph {
    int hyps, objs, k;
    std::vector<std::vector<int>> row;       // objects of each hypothesis, most similar first
    std::vector<std::vector<uint8_t>> deep;  // depth of each listed pair
    std::vector<uint8_t> dense;              // hyps x objs depth matrix

    uint8_t at(int i, int g) const { return dense[static_cast<size_t>(i) * objs + g]; }
};

struct Matching {
    std::vector<int> of_hyp, of_obj;
    std::vector<int> matched;  // matched hypotheses, in order of entry
    Matching(int hyps, int objs) : of_hyp(hyps, -1), of_obj(objs, -1) {}
};

// Shortest augmenting path from hypothesis i at threshold j; flips it and returns true if it exists.
bool augment(const Graph& graph, int j, Matching& m, int i) {
    std::vector<int> from(graph.objs, -1), queue{i};
    for (size_t head = 0; head < queue.size(); ++head) {
        const int a = queue[head];
        for (size_t e = 0; e < graph.row[a].size() && graph.deep[a][e] >= j; ++e) {
            int g = graph.row[a][e];
            if (from[g] >= 0) continue;
            from[g] = a;
            if (m.of_obj[g] < 0) {
                for (;;) {
                    const int b = from[g], previous = m.of_hyp[b];
                    m.of_hyp[b] = g;
                    m.of_obj[g] = b;
                    if (b == i) break;
                    g = previous;
                }
                m.matched.push_back(i);
                return true;
            }
            queue.push_back(m.of_obj[g]);
        }
    }
    return false;
}

// Objects from which an alternating path reaches a free object: one reverse search.
void free_set(const Graph& graph, int j, const Matching& m, std::vector<uint8_t>& inside) {
    inside.assign(graph.objs, 0);
    std::vector<int> queue;
    for (int g = 0; g < graph.objs; ++g)
        if (m.of_obj[g] < 0) {
            inside[g] = 1;
            queue.push_back(g);
        }
    for (size_t head = 0; head < queue.size(); ++head)
        for (int a : m.matched) {
            const int held = m.of_hyp[a];
            if (!inside[held] && graph.at(a, queue[head]) >= j) {
                inside[held] = 1;
                queue.push_back(held);
            }
        }
}

bool meets(const Graph& graph, int j, int i, const std::vector<uint8_t>& inside) {
    for (size_t e = 0; e < graph.row[i].size() && graph.deep[i][e] >= j; ++e)
        if (inside[graph.row[i][e]]) return true;
    return false;
}

int reach(const Graph& graph, int i) { return graph.deep[i].empty() ? 0 : graph.deep[i][0]; }

// The oracle under a convention with one carried matching. family[j-1] is the coherent matching at threshold j.
void oracle(const Graph& graph, const std::vector<int>& order, std::vector<int>& depth, std::vector<Matching>& family,
            std::vector<std::vector<uint8_t>>& free) {
    Matching m(graph.hyps, graph.objs);
    depth.assign(graph.hyps, 0);
    family.assign(graph.k, m);
    free.assign(graph.k, {});
    std::vector<uint8_t> inside;
    for (int j = graph.k; j >= 1; --j) {
        free_set(graph, j, m, inside);
        for (int i : order) {
            if (depth[i] || reach(graph, i) < j || !meets(graph, j, i, inside)) continue;
            augment(graph, j, m, i);
            depth[i] = j;
            free_set(graph, j, m, inside);
        }
        family[j - 1] = m;
        free[j - 1] = inside;
    }
}

// Whether the unconstrained matroid greedy at every threshold returns the basis of the chain.
bool nested(const Graph& graph, const std::vector<int>& order, const std::vector<int>& depth) {
    std::vector<uint8_t> inside;
    for (int j = 1; j <= graph.k; ++j) {
        Matching m(graph.hyps, graph.objs);
        free_set(graph, j, m, inside);
        for (int i : order) {
            if (reach(graph, i) < j || !meets(graph, j, i, inside)) continue;
            if (depth[i] < j) return false;
            augment(graph, j, m, i);
            free_set(graph, j, m, inside);
        }
    }
    return true;
}

// Whether the extension from every basis to the next lower one has no choice, so that one chain exists.
bool forced(const Graph& graph, const std::vector<int>& depth) {
    Matching m(graph.hyps, graph.objs);
    std::vector<uint8_t> inside;
    for (int j = graph.k; j >= 1; --j) {
        free_set(graph, j, m, inside);
        int able = 0, entering = 0;
        for (int i = 0; i < graph.hyps; ++i) {
            entering += depth[i] == j;
            able += depth[i] <= j && reach(graph, i) >= j && meets(graph, j, i, inside);
        }
        if (able != entering) return false;
        for (int i = 0; i < graph.hyps; ++i)
            if (depth[i] == j) augment(graph, j, m, i);
    }
    return true;
}

int find(std::vector<int>& parent, int a) {
    while (parent[a] != a) a = parent[a] = parent[parent[a]];
    return a;
}

// Interval search of the sharing census (see mocs.diagnostics.census): boxes b = (x1, y1, x2, y2) in a coordinate region.
struct Region {
    double low[4], high[4];
};

double overlap(const double* p, const double* q) {
    const double w = std::min(p[2], q[2]) - std::max(p[0], q[0]), h = std::min(p[3], q[3]) - std::max(p[1], q[1]);
    return w > 0 && h > 0 ? w * h : 0;
}

double area(const double* p) { return p[2] > p[0] && p[3] > p[1] ? (p[2] - p[0]) * (p[3] - p[1]) : 0; }

// One depth-first pass that does not split below `finest`. 1: a box with IoU >= u to both objects was found (written to
// witness); 0: every region was pruned, so none exists; -1: regions of size `finest` or the visit limit were left open.
int search(const double* a, const double* b, double u, const Region& root, double finest, int64_t cap, double* witness,
           int64_t& visited) {
    constexpr double outward = 1e-12;
    const double area_a = area(a), area_b = area(b), need = u * (1 + outward);
    bool open = false;
    std::vector<Region> stack{root};
    while (!stack.empty()) {
        Region q = stack.back();
        stack.pop_back();
        if (++visited > cap) return -1;
        const double largest[4] = {q.low[0], q.low[1], q.high[2], q.high[3]};
        const double smallest[4] = {q.high[0], q.high[1], q.low[2], q.low[3]};
        const double inner = area(smallest);
        // |b & A| <= |largest & A| and |b | A| >= |A| + |smallest - A| for every box of the region
        const double union_a = area_a + std::max(0.0, inner - overlap(smallest, a));
        const double union_b = area_b + std::max(0.0, inner - overlap(smallest, b));
        if (overlap(largest, a) * (1 + outward) + outward < u * union_a) continue;
        if (overlap(largest, b) * (1 + outward) + outward < u * union_b) continue;
        double centre[4];
        int axis = 0;
        for (int d = 0; d < 4; ++d) {
            centre[d] = (q.low[d] + q.high[d]) / 2;
            if (q.high[d] - q.low[d] > q.high[axis] - q.low[axis]) axis = d;
        }
        // accept a witness only with a margin that survives its exact verification
        const double c = area(centre), ia = overlap(centre, a), ib = overlap(centre, b);
        if (c > 0 && ia >= need * (c + area_a - ia) && ib >= need * (c + area_b - ib)) {
            std::copy(centre, centre + 4, witness);
            return 1;
        }
        if (q.high[axis] - q.low[axis] <= finest) {
            open = true;
            continue;
        }
        Region half = q;
        half.high[axis] = centre[axis];
        q.low[axis] = centre[axis];
        stack.push_back(half);
        stack.push_back(q);
    }
    return open ? -1 : 0;
}

// Passes of increasing resolution, so that a thin feasible set is met before its boundary is resolved finely.
int shareable(const double* a, const double* b, double u, int64_t cap, double* witness, int64_t& visited) {
    Region root;
    for (int d = 0; d < 2; ++d) {
        root.low[d] = root.low[d + 2] = std::min(a[d], b[d]);
        root.high[d] = root.high[d + 2] = std::max(a[d + 2], b[d + 2]);
    }
    const double side = std::max(root.high[0] - root.low[0], root.high[1] - root.low[1]);
    visited = 0;
    for (double finest = side / 32; finest > 1e-11 * side && visited <= cap; finest /= 4) {
        const int answer = search(a, b, u, root, finest, cap, witness, visited);
        if (answer >= 0) return answer;
    }
    return -1;
}

}  // namespace

extern "C" {

// Verdicts written to `verdict`: 0 the component needs the certified search, 1 one object, 2 one run, 3 nested greedy
// bases, 4 forced chain. Returns the number of components.
int32_t mocs_label(int32_t hyps, int32_t objs, int32_t k, const int64_t* row_ptr, const int32_t* col,
                   const uint8_t* deep, const int32_t* order, int32_t test, int32_t* out_depth, int32_t* out_family,
                   uint8_t* out_free, int32_t* comp_hyp, int32_t* comp_obj, int32_t* verdict) {
    std::fill(out_depth, out_depth + hyps, 0);
    std::fill(out_family, out_family + static_cast<int64_t>(k) * hyps, -1);
    std::fill(out_free, out_free + static_cast<int64_t>(k) * objs, 1);
    std::fill(comp_hyp, comp_hyp + hyps, -1);
    std::fill(comp_obj, comp_obj + objs, -1);

    std::vector<int> parent(hyps + objs);
    std::iota(parent.begin(), parent.end(), 0);
    for (int i = 0; i < hyps; ++i)
        for (int64_t e = row_ptr[i]; e < row_ptr[i + 1]; ++e) {
            const int a = find(parent, i), b = find(parent, hyps + col[e]);
            if (a != b) parent[std::max(a, b)] = std::min(a, b);
        }
    int count = 0;
    std::vector<int> id(hyps + objs, -1), local_hyp(hyps, -1), local_obj(objs, -1);
    std::vector<std::vector<int>> members, objects;
    for (int i = 0; i < hyps; ++i) {
        if (row_ptr[i] == row_ptr[i + 1]) continue;
        int& c = id[find(parent, i)];
        if (c < 0) {
            c = count++;
            members.emplace_back();
            objects.emplace_back();
        }
        comp_hyp[i] = c;
        local_hyp[i] = static_cast<int>(members[c].size());
        members[c].push_back(i);
    }
    for (int g = 0; g < objs; ++g) {
        const int c = id[find(parent, hyps + g)];
        if (c < 0) continue;
        comp_obj[g] = c;
        local_obj[g] = static_cast<int>(objects[c].size());
        objects[c].push_back(g);
    }
    std::vector<std::vector<int>> local_order(count);
    for (int t = 0; t < hyps; ++t)
        if (comp_hyp[order[t]] >= 0) local_order[comp_hyp[order[t]]].push_back(local_hyp[order[t]]);

    for (int c = 0; c < count; ++c) {
        Graph graph;
        graph.hyps = static_cast<int>(members[c].size());
        graph.objs = static_cast<int>(objects[c].size());
        graph.k = k;
        graph.row.resize(graph.hyps);
        graph.deep.resize(graph.hyps);
        graph.dense.assign(static_cast<size_t>(graph.hyps) * graph.objs, 0);
        for (int a = 0; a < graph.hyps; ++a)
            for (int64_t e = row_ptr[members[c][a]]; e < row_ptr[members[c][a] + 1]; ++e) {
                graph.row[a].push_back(local_obj[col[e]]);
                graph.deep[a].push_back(deep[e]);
                graph.dense[static_cast<size_t>(a) * graph.objs + local_obj[col[e]]] = deep[e];
            }
        std::vector<int> depth;
        std::vector<Matching> family;
        std::vector<std::vector<uint8_t>> free;
        oracle(graph, local_order[c], depth, family, free);
        for (int a = 0; a < graph.hyps; ++a) out_depth[members[c][a]] = depth[a];
        for (int j = 0; j < k; ++j) {
            for (int a = 0; a < graph.hyps; ++a)
                if (family[j].of_hyp[a] >= 0)
                    out_family[static_cast<int64_t>(j) * hyps + members[c][a]] = objects[c][family[j].of_hyp[a]];
            for (int g = 0; g < graph.objs; ++g) out_free[static_cast<int64_t>(j) * objs + objects[c][g]] = free[j][g];
        }
        int runs = 0;
        for (int j = 1; j <= k; ++j) runs += std::find(depth.begin(), depth.end(), j) != depth.end();
        verdict[c] = graph.objs == 1 ? 1
                     : runs <= 1     ? 2
                     : !test         ? 0
                     : nested(graph, local_order[c], depth) ? 3
                     : forced(graph, depth)                 ? 4
                                                            : 0;
    }
    return count;
}

// True positives of one image and one ranking at every threshold: hits[(j-1) * hyps + i].
// exact = 1: the i-th ranked hypothesis is a hit when it raises the size of a maximum matching of the prefix.
// exact = 0: the official rule, which gives it the most similar object still free (ties: higher index) and never revisits
// a pair.
void mocs_hits(int32_t hyps, int32_t objs, int32_t k, const int64_t* row_ptr, const int32_t* col, const uint8_t* deep,
               const double* similarity, const int32_t* order, int32_t count, int32_t exact, uint8_t* hits) {
    std::fill(hits, hits + static_cast<int64_t>(k) * hyps, 0);
    Graph graph;
    graph.hyps = hyps;
    graph.objs = objs;
    graph.k = k;
    if (exact) {
        graph.row.resize(hyps);
        graph.deep.resize(hyps);
        for (int i = 0; i < hyps; ++i) {
            graph.row[i].assign(col + row_ptr[i], col + row_ptr[i + 1]);
            graph.deep[i].assign(deep + row_ptr[i], deep + row_ptr[i + 1]);
        }
    }
    for (int j = 1; j <= k; ++j) {
        uint8_t* out = hits + static_cast<int64_t>(j - 1) * hyps;
        if (exact) {
            Matching m(hyps, objs);
            for (int t = 0; t < count; ++t) out[order[t]] = augment(graph, j, m, order[t]);
            continue;
        }
        std::vector<uint8_t> taken(objs, 0);
        for (int t = 0; t < count; ++t) {
            const int i = order[t];
            int best = -1;
            double value = 0;
            for (int64_t e = row_ptr[i]; e < row_ptr[i + 1] && deep[e] >= j; ++e)
                if (!taken[col[e]] && (best < 0 || similarity[e] > value || (similarity[e] == value && col[e] > best))) {
                    best = col[e];
                    value = similarity[e];
                }
            if (best >= 0) taken[best] = out[i] = 1;
        }
    }
}

// Sharing decisions for `count` object pairs at one threshold each.
void mocs_shareable(int64_t count, const double* a, const double* b, const double* u, int64_t cap, int32_t* verdict,
                    double* witness, int64_t* visited) {
    for (int64_t p = 0; p < count; ++p)
        verdict[p] = shareable(a + 4 * p, b + 4 * p, u[p], cap, witness + 4 * p, visited[p]);
}

// Exchange presolve of one component (see mocs.core.projection.exchange_presolve): keep[i] = 0 when hypothesis i lies
// in the span, at the lowest threshold, of the earlier hypotheses that dominate it at every threshold.
void mocs_presolve(int32_t hyps, int32_t objs, const uint8_t* dense, const int32_t* order, uint8_t* keep) {
    Graph graph;
    graph.hyps = hyps;
    graph.objs = objs;
    graph.k = 1;
    graph.row.resize(hyps);
    graph.deep.resize(hyps);
    graph.dense.assign(dense, dense + static_cast<size_t>(hyps) * objs);
    for (int i = 0; i < hyps; ++i)
        for (int g = 0; g < objs; ++g)
            if (graph.at(i, g)) {
                graph.row[i].push_back(g);
                graph.deep[i].push_back(1);
            }
    for (int t = 0; t < hyps; ++t) {
        const int a = order[t];
        const uint8_t* mine = dense + static_cast<size_t>(a) * objs;
        Matching m(hyps, objs);
        for (int s = 0; s < t; ++s) {
            const uint8_t* other = dense + static_cast<size_t>(order[s]) * objs;
            bool dominates = true;
            for (int g = 0; g < objs && dominates; ++g) dominates = other[g] >= mine[g];
            if (dominates) augment(graph, 1, m, order[s]);
        }
        keep[a] = m.matched.empty() ? 1 : augment(graph, 1, m, a);
    }
}

}  // extern "C"
