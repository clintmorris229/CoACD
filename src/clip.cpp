#include "clip.h"
#include "process.h"
#include "CDTUtils.h"
#include "CDT.h"
#include <climits>
#include <cmath>
#include <cstdint>

namespace coacd
{
    namespace
    {
        template <typename V>
        struct StampedEdgeMap
        {
            struct Entry
            {
                uint64_t key;
                V val;
                uint32_t gen;
            };
            vector<Entry> table;
            uint32_t mask = 0;
            uint32_t cur_gen = 1;
            size_t count = 0;

            static inline uint64_t pack(int a, int b)
            {
                return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
            }
            static inline uint64_t pack_undirected(int a, int b)
            {
                if (a > b)
                    std::swap(a, b);
                return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
            }
            static inline uint32_t hash_key(uint64_t key)
            {
                uint64_t h = (key ^ (key >> 32)) * 0x9E3779B97F4A7C15ULL;
                return (uint32_t)(h ^ (h >> 32));
            }

            void reset(size_t expected)
            {
                size_t cap = 64;
                size_t needed = expected * 2 + 16;
                while (cap < needed)
                    cap <<= 1;
                if (table.size() < cap)
                {
                    table.assign(cap, Entry{0, V{}, 0});
                    mask = (uint32_t)(cap - 1);
                    cur_gen = 1;
                }
                else
                {
                    if (++cur_gen == 0)
                    {
                        for (auto &e : table)
                            e.gen = 0;
                        cur_gen = 1;
                    }
                }
                count = 0;
            }

            void grow()
            {
                size_t new_cap = table.size() ? table.size() * 2 : 64;
                vector<Entry> nt(new_cap, Entry{0, V{}, 0});
                uint32_t nmask = (uint32_t)(new_cap - 1);
                for (const auto &e : table)
                {
                    if (e.gen == cur_gen)
                    {
                        uint32_t idx = hash_key(e.key) & nmask;
                        while (nt[idx].gen == 1)
                            idx = (idx + 1) & nmask;
                        nt[idx] = {e.key, e.val, 1};
                    }
                }
                table.swap(nt);
                mask = nmask;
                cur_gen = 1;
            }

            inline V *find_ptr(uint64_t key)
            {
                uint32_t idx = hash_key(key) & mask;
                while (table[idx].gen == cur_gen)
                {
                    if (table[idx].key == key)
                        return &table[idx].val;
                    idx = (idx + 1) & mask;
                }
                return nullptr;
            }

            inline bool contains(uint64_t key) const
            {
                uint32_t idx = hash_key(key) & mask;
                while (table[idx].gen == cur_gen)
                {
                    if (table[idx].key == key)
                        return true;
                    idx = (idx + 1) & mask;
                }
                return false;
            }

            inline void set(uint64_t key, const V &val)
            {
                if ((count + 1) * 2 > table.size())
                    grow();
                uint32_t idx = hash_key(key) & mask;
                while (table[idx].gen == cur_gen)
                {
                    if (table[idx].key == key)
                    {
                        table[idx].val = val;
                        return;
                    }
                    idx = (idx + 1) & mask;
                }
                table[idx].key = key;
                table[idx].val = val;
                table[idx].gen = cur_gen;
                ++count;
            }
        };

        struct StampedIntArray
        {
            vector<int> val;
            vector<uint32_t> gen;
            uint32_t cur_gen = 1;

            void reset(size_t n)
            {
                if (val.size() < n)
                {
                    val.resize(n);
                    gen.assign(n, 0);
                    cur_gen = 1;
                }
                else
                {
                    if (++cur_gen == 0)
                    {
                        std::fill(gen.begin(), gen.end(), 0);
                        cur_gen = 1;
                    }
                }
            }

            inline int *find_ptr(int id)
            {
                return (gen[id] == cur_gen) ? &val[id] : nullptr;
            }

            inline void set(int id, int v)
            {
                val[id] = v;
                gen[id] = cur_gen;
            }
        };

        struct BorderSpatialHash
        {
            static constexpr uint32_t NUM_BUCKETS = 4096;
            static constexpr uint32_t MASK = NUM_BUCKETS - 1;
            struct Bucket
            {
                int head;
                uint32_t gen;
            };
            Bucket buckets[NUM_BUCKETS];
            uint32_t cur_gen = 1;
            vector<int> next;
            int drop_axis = -1;

            BorderSpatialHash()
            {
                for (uint32_t i = 0; i < NUM_BUCKETS; ++i)
                    buckets[i] = {-1, 0};
            }

            void reset(int axis)
            {
                drop_axis = axis;
                next.clear();
                if (++cur_gen == 0)
                {
                    for (uint32_t i = 0; i < NUM_BUCKETS; ++i)
                        buckets[i].gen = 0;
                    cur_gen = 1;
                }
            }

            static inline uint32_t hash2(int64_t u, int64_t v)
            {
                return (uint32_t)(((uint64_t)u * 73856093ULL) ^ ((uint64_t)v * 19349663ULL)) & MASK;
            }

            static inline uint32_t hash3(int64_t x, int64_t y, int64_t z)
            {
                return (uint32_t)(((uint64_t)x * 73856093ULL) ^ ((uint64_t)y * 19349663ULL) ^ ((uint64_t)z * 83492791ULL)) & MASK;
            }

            inline int find_or_add(vector<vec3d> &border, const vec3d &pt, int &idx)
            {
                constexpr double inv_h = 9999.0;
                constexpr double max_coord = 1e12;
                if (!std::isfinite(pt[0]) || !std::isfinite(pt[1]) || !std::isfinite(pt[2]) ||
                    std::fabs(pt[0]) > max_coord || std::fabs(pt[1]) > max_coord || std::fabs(pt[2]) > max_coord)
                {
                    for (int i = 0; i < (int)border.size(); ++i)
                    {
                        if (fabs(border[i][0] - pt[0]) < 1e-4 &&
                            fabs(border[i][1] - pt[1]) < 1e-4 &&
                            fabs(border[i][2] - pt[2]) < 1e-4)
                        {
                            return i;
                        }
                    }
                    int new_id = idx++;
                    border.push_back(pt);
                    next.push_back(-1);
                    return new_id;
                }
                int best = INT_MAX;
                uint32_t home = 0;
                if (drop_axis >= 0)
                {
                    int a0 = (drop_axis == 0) ? 1 : 0;
                    int a1 = (drop_axis == 2) ? 1 : 2;
                    int64_t cu = (int64_t)std::floor(pt[a0] * inv_h);
                    int64_t cv = (int64_t)std::floor(pt[a1] * inv_h);
                    home = hash2(cu, cv);
                    for (int64_t du = -1; du <= 1; ++du)
                    {
                        for (int64_t dv = -1; dv <= 1; ++dv)
                        {
                            uint32_t b = hash2(cu + du, cv + dv);
                            if (buckets[b].gen == cur_gen)
                            {
                                for (int i = buckets[b].head; i != -1; i = next[i])
                                {
                                    if (i < best &&
                                        fabs(border[i][0] - pt[0]) < 1e-4 &&
                                        fabs(border[i][1] - pt[1]) < 1e-4 &&
                                        fabs(border[i][2] - pt[2]) < 1e-4)
                                    {
                                        best = i;
                                    }
                                }
                            }
                        }
                    }
                }
                else
                {
                    int64_t cx = (int64_t)std::floor(pt[0] * inv_h);
                    int64_t cy = (int64_t)std::floor(pt[1] * inv_h);
                    int64_t cz = (int64_t)std::floor(pt[2] * inv_h);
                    home = hash3(cx, cy, cz);
                    for (int64_t dx = -1; dx <= 1; ++dx)
                    {
                        for (int64_t dy = -1; dy <= 1; ++dy)
                        {
                            for (int64_t dz = -1; dz <= 1; ++dz)
                            {
                                uint32_t b = hash3(cx + dx, cy + dy, cz + dz);
                                if (buckets[b].gen == cur_gen)
                                {
                                    for (int i = buckets[b].head; i != -1; i = next[i])
                                    {
                                        if (i < best &&
                                            fabs(border[i][0] - pt[0]) < 1e-4 &&
                                            fabs(border[i][1] - pt[1]) < 1e-4 &&
                                            fabs(border[i][2] - pt[2]) < 1e-4)
                                        {
                                            best = i;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                if (best != INT_MAX)
                    return best;

                int new_id = idx++;
                border.push_back(pt);
                int prev_head = (buckets[home].gen == cur_gen) ? buckets[home].head : -1;
                next.push_back(prev_head);
                buckets[home].head = new_id;
                buckets[home].gen = cur_gen;
                return new_id;
            }
        };

        inline int addPointFast(StampedIntArray &vertex_map, BorderSpatialHash &bhash, vector<vec3d> &border, const vec3d &pt, int id, int &idx)
        {
            if (int *p = vertex_map.find_ptr(id))
                return *p;
            int res = bhash.find_or_add(border, pt, idx);
            vertex_map.set(id, res);
            return res;
        }

        inline int addEdgePointFast(StampedEdgeMap<int> &edge_map, BorderSpatialHash &bhash, vector<vec3d> &border, const vec3d &pt, int id1, int id2, int &idx)
        {
            uint64_t key = StampedEdgeMap<int>::pack_undirected(id1, id2);
            if (int *p = edge_map.find_ptr(key))
                return *p;
            int res = bhash.find_or_add(border, pt, idx);
            edge_map.set(key, res);
            return res;
        }

        void RemoveOutlierTrianglesFast(const vector<vec3d> &border, const vector<vec3d> &overlap,
                                        const vector<pair<int, int>> &border_edges, const vector<vec3i> &border_triangles,
                                        int oriN, vector<int> &vertex_map, vector<vec3d> &final_border, vector<vec3i> &final_triangles)
        {
            thread_local StampedEdgeMap<pair<int, int>> edge_map;
            thread_local StampedEdgeMap<uint8_t> border_map;
            thread_local StampedEdgeMap<uint8_t> same_edge_map;
            thread_local vector<uint8_t> overlap_map;
            thread_local vector<uint8_t> add_vertex;
            thread_local vector<uint8_t> remove_map;
            thread_local vector<pair<int, int>> bfs_q;

            const int v_lenth = (int)border.size();
            const int f_lenth = (int)border_triangles.size();
            const int num_be = (int)border_edges.size();

            same_edge_map.reset(num_be);
            border_map.reset(num_be * 2);
            edge_map.reset(f_lenth * 3 / 2 + 16);

            add_vertex.assign(v_lenth, 0);
            remove_map.assign(f_lenth, 0);

            const bool has_overlap = !overlap.empty();
            if (has_overlap)
            {
                overlap_map.assign(v_lenth + 1, 0);
                for (int i = 0; i < (int)overlap.size(); i++)
                    for (int j = 0; j < v_lenth; j++)
                        if (SamePointDetect(overlap[i], border[j]))
                            overlap_map[j + 1] = 1;
            }

            auto face_overlap = [&](const vec3i &t) -> bool {
                return has_overlap && (overlap_map[t[0]] || overlap_map[t[1]] || overlap_map[t[2]]);
            };

            for (int i = 0; i < num_be; i++)
            {
                same_edge_map.set(StampedEdgeMap<uint8_t>::pack(border_edges[i].first, border_edges[i].second), 1);
            }
            for (int i = 0; i < num_be; i++)
            {
                int v0 = border_edges[i].first, v1 = border_edges[i].second;
                uint64_t k10 = StampedEdgeMap<uint8_t>::pack(v1, v0);
                if (!same_edge_map.contains(k10))
                {
                    border_map.set(StampedEdgeMap<uint8_t>::pack(v0, v1), 1);
                    border_map.set(k10, 1);
                }
            }

            auto add_tri_edge = [&](int a, int b, int tri_idx) {
                uint64_t ab = StampedEdgeMap<pair<int, int>>::pack(a, b);
                uint64_t ba = StampedEdgeMap<pair<int, int>>::pack(b, a);
                if (!(same_edge_map.contains(ba) && same_edge_map.contains(ab)))
                {
                    if (auto *e = edge_map.find_ptr(ba))
                        e->second = tri_idx;
                    else
                        edge_map.set(ab, {tri_idx, -1});
                }
            };

            for (int i = 0; i < f_lenth; i++)
            {
                int v0 = border_triangles[i][0];
                int v1 = border_triangles[i][1];
                int v2 = border_triangles[i][2];
                if (!(v0 >= 1 && v0 <= v_lenth && v1 >= 1 && v1 <= v_lenth && v2 >= 1 && v2 <= v_lenth))
                    continue;
                add_tri_edge(v0, v1, i);
                add_tri_edge(v1, v2, i);
                add_tri_edge(v2, v0, i);
            }

            bfs_q.assign(border_edges.begin(), border_edges.end());
            final_triangles.reserve(f_lenth);
            size_t q_head = 0;
            while (q_head < bfs_q.size())
            {
                int i = (int)q_head;
                int v0 = bfs_q[q_head].first;
                int v1 = bfs_q[q_head].second;
                ++q_head;

                uint64_t k01 = StampedEdgeMap<pair<int, int>>::pack(v0, v1);
                uint64_t k10 = StampedEdgeMap<pair<int, int>>::pack(v1, v0);

                if (i < num_be)
                {
                    if (auto *e10 = edge_map.find_ptr(k10))
                    {
                        int idx2 = e10->second;
                        if (idx2 != -1)
                            remove_map[idx2] = 1;
                        int idx = e10->first;
                        if (idx != -1 && !remove_map[idx] && !face_overlap(border_triangles[idx]))
                        {
                            remove_map[idx] = 1;
                            const vec3i &tri = border_triangles[idx];
                            final_triangles.push_back(tri);
                            int p0 = tri[0], p1 = tri[1], p2 = tri[2];
                            add_vertex[p0 - 1] = 1;
                            add_vertex[p1 - 1] = 1;
                            add_vertex[p2 - 1] = 1;

                            if (p2 != v0 && p2 != v1)
                            {
                                if (!border_map.contains(StampedEdgeMap<uint8_t>::pack(p1, p2)))
                                    bfs_q.emplace_back(p1, p2);
                                if (!border_map.contains(StampedEdgeMap<uint8_t>::pack(p2, p0)))
                                    bfs_q.emplace_back(p2, p0);
                            }
                            else if (p1 != v0 && p1 != v1)
                            {
                                if (!border_map.contains(StampedEdgeMap<uint8_t>::pack(p1, p2)))
                                    bfs_q.emplace_back(p1, p2);
                                if (!border_map.contains(StampedEdgeMap<uint8_t>::pack(p0, p1)))
                                    bfs_q.emplace_back(p0, p1);
                            }
                            else if (p0 != v0 && p0 != v1)
                            {
                                if (!border_map.contains(StampedEdgeMap<uint8_t>::pack(p0, p1)))
                                    bfs_q.emplace_back(p0, p1);
                                if (!border_map.contains(StampedEdgeMap<uint8_t>::pack(p2, p0)))
                                    bfs_q.emplace_back(p2, p0);
                            }
                        }
                    }
                    else if (auto *e01 = edge_map.find_ptr(k01))
                    {
                        int idx1 = e01->first;
                        if (idx1 != -1)
                            remove_map[idx1] = 1;
                        int idx = e01->second;
                        if (idx != -1 && !remove_map[idx] && !face_overlap(border_triangles[idx]))
                        {
                            remove_map[idx] = 1;
                            const vec3i &tri = border_triangles[idx];
                            final_triangles.push_back(tri);
                            int p0 = tri[0], p1 = tri[1], p2 = tri[2];
                            add_vertex[p0 - 1] = 1;
                            add_vertex[p1 - 1] = 1;
                            add_vertex[p2 - 1] = 1;

                            if (p2 != v0 && p2 != v1)
                            {
                                if (!border_map.contains(StampedEdgeMap<uint8_t>::pack(p2, p1)))
                                    bfs_q.emplace_back(p2, p1);
                                if (!border_map.contains(StampedEdgeMap<uint8_t>::pack(p0, p2)))
                                    bfs_q.emplace_back(p0, p2);
                            }
                            else if (p1 != v0 && p1 != v1)
                            {
                                if (!border_map.contains(StampedEdgeMap<uint8_t>::pack(p2, p1)))
                                    bfs_q.emplace_back(p2, p1);
                                if (!border_map.contains(StampedEdgeMap<uint8_t>::pack(p1, p0)))
                                    bfs_q.emplace_back(p1, p0);
                            }
                            else if (p0 != v0 && p0 != v1)
                            {
                                if (!border_map.contains(StampedEdgeMap<uint8_t>::pack(p1, p0)))
                                    bfs_q.emplace_back(p1, p0);
                                if (!border_map.contains(StampedEdgeMap<uint8_t>::pack(p0, p2)))
                                    bfs_q.emplace_back(p0, p2);
                            }
                        }
                    }
                }
                else
                {
                    auto *e = edge_map.find_ptr(k01);
                    if (!e)
                        e = edge_map.find_ptr(k10);
                    if (e)
                    {
                        int idxs[2] = {e->first, e->second};
                        for (int j = 0; j < 2; j++)
                        {
                            int idx = idxs[j];
                            if (idx != -1 && !remove_map[idx])
                            {
                                remove_map[idx] = 1;
                                const vec3i &tri = border_triangles[idx];
                                final_triangles.push_back(tri);
                                int p0 = tri[0], p1 = tri[1], p2 = tri[2];
                                add_vertex[p0 - 1] = 1;
                                add_vertex[p1 - 1] = 1;
                                add_vertex[p2 - 1] = 1;

                                if (p2 != v0 && p2 != v1)
                                {
                                    bfs_q.emplace_back(p1, p2);
                                    bfs_q.emplace_back(p2, p0);
                                }
                                else if (p1 != v0 && p1 != v1)
                                {
                                    bfs_q.emplace_back(p1, p2);
                                    bfs_q.emplace_back(p0, p1);
                                }
                                else if (p0 != v0 && p0 != v1)
                                {
                                    bfs_q.emplace_back(p0, p1);
                                    bfs_q.emplace_back(p2, p0);
                                }
                            }
                        }
                    }
                }
            }

            vertex_map.assign(v_lenth + 1, 0);
            final_border.reserve(v_lenth);
            int index = 0;
            for (int i = 0; i < v_lenth; i++)
            {
                if (i < oriN || add_vertex[i])
                {
                    final_border.push_back(border[i]);
                    vertex_map[i + 1] = ++index;
                }
            }
        }
    } // namespace
    void Writepoints(vector<array<double, 2>> points, string filename)
    {
        std::ofstream os(filename);
        for (int n = 0; n < (int)points.size(); n++)
        {
            os << "v " << points[n][0] << " " << points[n][1] << " 0"
               << "\n";
        }
        os.close();
    }

    void PrintEdgeSet(vector<pair<int, int>> edges)
    {
        ofstream of("../edge.txt");
        for (int i = 0; i < (int)edges.size(); i++)
        {
            of << i + 1 << ' ' << edges[i].first << ' ' << edges[i].second << endl;
        }
        of.close();
    }

    bool CreatePlaneRotationMatrix(vector<vec3d> &border, const vector<pair<int, int>> &border_edges, vec3d &T, double R[3][3], Plane &plane)
    {
        int idx0 = 0;
        int idx1;
        int idx2;
        bool flag = 0;

        for (int i = 1; i < (int)border.size(); i++)
        {
            double dist = sqrt(pow(border[idx0][0] - border[i][0], 2) + pow(border[idx0][1] - border[i][1], 2) + pow(border[idx0][2] - border[i][2], 2));
            if (dist > 0.01)
            {
                flag = 1;
                idx1 = i;
                break;
            }
        }
        if (!flag)
            return false;
        flag = 0;

        for (int i = 2; i < (int)border.size(); i++)
        {
            if (i == idx1)
                continue;
            vec3d p0 = border[idx0];
            vec3d p1 = border[idx1];
            vec3d p2 = border[i];
            vec3d AB, BC;
            AB[0] = p1[0] - p0[0];
            AB[1] = p1[1] - p0[1];
            AB[2] = p1[2] - p0[2];
            BC[0] = p2[0] - p1[0];
            BC[1] = p2[1] - p1[1];
            BC[2] = p2[2] - p1[2];

            double dot_product = AB[0] * BC[0] + AB[1] * BC[1] + AB[2] * BC[2];
            double res = dot_product / (sqrt(pow(AB[0], 2) + pow(AB[1], 2) + pow(AB[2], 2)) * sqrt(pow(BC[0], 2) + pow(BC[1], 2) + pow(BC[2], 2)));
            if (fabs(fabs(res) - 1) > 1e-6 && fabs(res) < INF) // AB not \\ BC, dot product != 1
            {
                flag = 1;
                idx2 = i;
                break;
            }
        }
        if (!flag)
            return false;

        double t0, t1, t2;
        vec3d p0 = border[idx0], p1 = border[idx1], p2 = border[idx2];
        vec3d normal = CalFaceNormal(p0, p1, p2);

        if (normal[0] * plane.a > 0 || normal[1] * plane.b > 0 || normal[2] * plane.c > 0)
        {
            p0 = border[idx2];
            p1 = border[idx1];
            p2 = border[idx0];
        }
        plane.pFlag = true;
        plane.p0 = p2;
        plane.p1 = p1;
        plane.p2 = p0;

        // translate to origin
        T = p0;

        // rotation matrix
        double eps = 0.0;
        R[0][0] = (p0[0] - p1[0]) / (sqrt(pow(p0[0] - p1[0], 2) + pow(p0[1] - p1[1], 2) + pow(p0[2] - p1[2], 2)) + eps);
        R[0][1] = (p0[1] - p1[1]) / (sqrt(pow(p0[0] - p1[0], 2) + pow(p0[1] - p1[1], 2) + pow(p0[2] - p1[2], 2)) + eps);
        R[0][2] = (p0[2] - p1[2]) / (sqrt(pow(p0[0] - p1[0], 2) + pow(p0[1] - p1[1], 2) + pow(p0[2] - p1[2], 2)) + eps);

        t0 = (p2[2] - p0[2]) * R[0][1] - (p2[1] - p0[1]) * R[0][2];
        t1 = (p2[0] - p0[0]) * R[0][2] - (p2[2] - p0[2]) * R[0][0];
        t2 = (p2[1] - p0[1]) * R[0][0] - (p2[0] - p0[0]) * R[0][1];
        R[2][0] = t0 / (sqrt(pow(t0, 2) + pow(t1, 2) + pow(t2, 2)) + eps);
        R[2][1] = t1 / (sqrt(pow(t0, 2) + pow(t1, 2) + pow(t2, 2)) + eps);
        R[2][2] = t2 / (sqrt(pow(t0, 2) + pow(t1, 2) + pow(t2, 2)) + eps);

        t0 = R[2][2] * R[0][1] - R[2][1] * R[0][2];
        t1 = R[2][0] * R[0][2] - R[2][2] * R[0][0];
        t2 = R[2][1] * R[0][0] - R[2][0] * R[0][1];
        R[1][0] = t0 / (sqrt(pow(t0, 2) + pow(t1, 2) + pow(t2, 2)) + eps);
        R[1][1] = t1 / (sqrt(pow(t0, 2) + pow(t1, 2) + pow(t2, 2)) + eps);
        R[1][2] = t2 / (sqrt(pow(t0, 2) + pow(t1, 2) + pow(t2, 2)) + eps);

        return true;
    }

    short Triangulation(vector<vec3d> &border, const vector<pair<int, int>> &border_edges, vector<vec3i> &border_triangles, Plane &plane)
    {
        double R[3][3];
        vec3d T;

        bool flag = CreatePlaneRotationMatrix(border, border_edges, T, R, plane);
        if (!flag)
            return 1;

        vector<array<double, 2>> points;
        points.reserve(border.size());

        double x_min = INF, x_max = -INF, y_min = INF, y_max = -INF;
        for (int i = 0; i < (int)border.size(); i++)
        {
            double x, y, z, px, py;
            x = border[i][0] - T[0];
            y = border[i][1] - T[1];
            z = border[i][2] - T[2];

            px = R[0][0] * x + R[0][1] * y + R[0][2] * z;
            py = R[1][0] * x + R[1][1] * y + R[1][2] * z;

            points.push_back({px, py});

            x_min = min(x_min, px);
            x_max = max(x_max, px);
            y_min = min(y_min, py);
            y_max = max(y_max, py);
        }

        int borderN = (int)points.size();

        // In rare cases with vertices very close together, CDT may raise
        // errors from topological inconsistencies if minDistToConstraintEdge
        // is too low. Using 5e-17 is 10x higher than a threshold seen to
        // prevent this error on 1 problematic polygon made by CoACD: 
        // https://gist.github.com/cstegel/d8dbadadb45567d61fcfa4bfa78c9150
        CDT::Triangulation<double> cdt(
            CDT::detail::defaults::vertexInsertionOrder,
            CDT::IntersectingConstraintEdges::TryResolve,
            /*minDistToConstraintEdge=*/5e-17);
        
        try
        {
            cdt.insertVertices(
                points.begin(),
                points.end(),
                [](const std::array<double, 2> &p)
                { return p[0]; },
                [](const std::array<double, 2> &p)
                { return p[1]; });
            cdt.insertEdges(
                border_edges.begin(),
                border_edges.end(),
                [](const std::pair<int, int> &p)
                { return (int)p.first - 1; },
                [](const std::pair<int, int> &p)
                { return (int)p.second - 1; });
            cdt.eraseSuperTriangle();
        }
        catch (const std::runtime_error &e)
        {
            return 2;
        }

        border_triangles.reserve(cdt.triangles.size());
        for (size_t i = 0; i < (size_t)cdt.triangles.size(); i++)
        {
            border_triangles.push_back({(int)cdt.triangles[i].vertices[0] + 1,
                                        (int)cdt.triangles[i].vertices[1] + 1,
                                        (int)cdt.triangles[i].vertices[2] + 1});
        }

        for (int i = (int)border.size(); i < borderN; i++)
        {
            double x, y, z;
            CDT::V2d<double> vertex = cdt.vertices[i];
            x = R[0][0] * vertex.x + R[1][0] * vertex.y + T[0];
            y = R[0][1] * vertex.x + R[1][1] * vertex.y + T[1];
            z = R[0][2] * vertex.x + R[1][2] * vertex.y + T[2];
            border.push_back({x, y, z});
        }

        return 0;
    }

    void RemoveOutlierTriangles(const vector<vec3d> &border, const vector<vec3d> &overlap, const vector<pair<int, int>> &border_edges, const vector<vec3i> &border_triangles, int oriN,
                                map<int, int> &vertex_map, vector<vec3d> &final_border, vector<vec3i> &final_triangles)
    {
        vector<int> flat_map;
        RemoveOutlierTrianglesFast(border, overlap, border_edges, border_triangles, oriN, flat_map, final_border, final_triangles);
        for (int i = 1; i < (int)flat_map.size(); i++)
            if (flat_map[i] != 0)
                vertex_map[i] = flat_map[i];
    }

    bool Clip(const Model &mesh, Model &pos, Model &neg, Plane &plane, double &cut_area, bool foo)
    {
        thread_local vector<vec3d> border;
        thread_local vector<vec3d> overlap;
        thread_local vector<vec3i> border_triangles, final_triangles;
        thread_local vector<pair<int, int>> border_edges;
        thread_local vector<int> border_map;
        thread_local vector<vec3d> final_border;
        thread_local vector<int8_t> side;
        thread_local vector<uint8_t> pos_map;
        thread_local vector<uint8_t> neg_map;
        thread_local vector<int> pos_proj;
        thread_local vector<int> neg_proj;
        thread_local StampedEdgeMap<int> edge_map;
        thread_local StampedIntArray vertex_map;
        thread_local BorderSpatialHash bhash;

        border.clear();
        overlap.clear();
        border_triangles.clear();
        final_triangles.clear();
        border_edges.clear();
        border_map.clear();
        final_border.clear();

        const int N = (int)mesh.points.size();
        const int T = (int)mesh.triangles.size();
        int idx = 0;

        side.resize(N);
        int drop_axis = -1;
        if (plane.a == 1.0 && plane.b == 0.0 && plane.c == 0.0)
        {
            drop_axis = 0;
            const double d = plane.d;
            for (int i = 0; i < N; ++i)
            {
                double res = mesh.points[i][0] + d;
                side[i] = (res > 1e-6) ? 1 : ((res < -1e-6) ? -1 : 0);
            }
        }
        else if (plane.a == 0.0 && plane.b == 1.0 && plane.c == 0.0)
        {
            drop_axis = 1;
            const double d = plane.d;
            for (int i = 0; i < N; ++i)
            {
                double res = mesh.points[i][1] + d;
                side[i] = (res > 1e-6) ? 1 : ((res < -1e-6) ? -1 : 0);
            }
        }
        else if (plane.a == 0.0 && plane.b == 0.0 && plane.c == 1.0)
        {
            drop_axis = 2;
            const double d = plane.d;
            for (int i = 0; i < N; ++i)
            {
                double res = mesh.points[i][2] + d;
                side[i] = (res > 1e-6) ? 1 : ((res < -1e-6) ? -1 : 0);
            }
        }
        else
        {
            for (int i = 0; i < N; ++i)
                side[i] = (int8_t)plane.Side(mesh.points[i]);
        }

        pos_map.assign(N, 0);
        neg_map.assign(N, 0);
        edge_map.reset(std::max(64, N / 8));
        vertex_map.reset(N);
        bhash.reset(drop_axis);

        pos.triangles.reserve(T / 2 + 64);
        neg.triangles.reserve(T / 2 + 64);

        for (int i = 0; i < T; i++)
        {
            const vec3i &tri = mesh.triangles[i];
            int id0 = tri[0];
            int id1 = tri[1];
            int id2 = tri[2];
            int s0 = side[id0], s1 = side[id1], s2 = side[id2];
            int sum = s0 + s1 + s2;

            if (sum >= 2)
            {
                pos_map[id0] = 1;
                pos_map[id1] = 1;
                pos_map[id2] = 1;
                pos.triangles.push_back(tri);
                continue;
            }
            if (sum <= -2)
            {
                neg_map[id0] = 1;
                neg_map[id1] = 1;
                neg_map[id2] = 1;
                neg.triangles.push_back(tri);
                continue;
            }

            const vec3d &p0 = mesh.points[id0];
            const vec3d &p1 = mesh.points[id1];
            const vec3d &p2 = mesh.points[id2];
            if (s0 == 0 && s1 == 0 && s2 == 0)
            {
                s0 = s1 = s2 = plane.CutSide(p0, p1, p2, plane);
                sum = s0 + s1 + s2;
                overlap.push_back(p0);
                overlap.push_back(p1);
                overlap.push_back(p2);
            }

            if (sum == 3 || sum == 2 || (sum == 1 && ((s0 == 1 && s1 == 0 && s2 == 0) || (s0 == 0 && s1 == 1 && s2 == 0) || (s0 == 0 && s1 == 0 && s2 == 1)))) // pos side
            {
                pos_map[id0] = 1;
                pos_map[id1] = 1;
                pos_map[id2] = 1;
                pos.triangles.push_back(tri);
                // the plane cross the triangle edge
                if (sum == 1)
                {
                    if (s0 == 1 && s1 == 0 && s2 == 0)
                    {
                        int v1 = addPointFast(vertex_map, bhash, border, p1, id1, idx);
                        int v2 = addPointFast(vertex_map, bhash, border, p2, id2, idx);
                        if (v1 != v2)
                            border_edges.emplace_back(v1 + 1, v2 + 1);
                    }
                    else if (s0 == 0 && s1 == 1 && s2 == 0)
                    {
                        int v2 = addPointFast(vertex_map, bhash, border, p2, id2, idx);
                        int v0 = addPointFast(vertex_map, bhash, border, p0, id0, idx);
                        if (v2 != v0)
                            border_edges.emplace_back(v2 + 1, v0 + 1);
                    }
                    else if (s0 == 0 && s1 == 0 && s2 == 1)
                    {
                        int v0 = addPointFast(vertex_map, bhash, border, p0, id0, idx);
                        int v1 = addPointFast(vertex_map, bhash, border, p1, id1, idx);
                        if (v0 != v1)
                            border_edges.emplace_back(v0 + 1, v1 + 1);
                    }
                }
            }
            else if (sum == -3 || sum == -2 || (sum == -1 && ((s0 == -1 && s1 == 0 && s2 == 0) || (s0 == 0 && s1 == -1 && s2 == 0) || (s0 == 0 && s1 == 0 && s2 == -1)))) // neg side
            {
                neg_map[id0] = 1;
                neg_map[id1] = 1;
                neg_map[id2] = 1;
                neg.triangles.push_back(tri);
                // the plane cross the triangle edge
                if (sum == -1)
                {
                    if (s0 == -1 && s1 == 0 && s2 == 0)
                    {
                        int v2 = addPointFast(vertex_map, bhash, border, p2, id2, idx);
                        int v1 = addPointFast(vertex_map, bhash, border, p1, id1, idx);
                        if (v2 != v1)
                            border_edges.emplace_back(v2 + 1, v1 + 1);
                    }
                    else if (s0 == 0 && s1 == -1 && s2 == 0)
                    {
                        int v0 = addPointFast(vertex_map, bhash, border, p0, id0, idx);
                        int v2 = addPointFast(vertex_map, bhash, border, p2, id2, idx);
                        if (v0 != v2)
                            border_edges.emplace_back(v0 + 1, v2 + 1);
                    }
                    else if (s0 == 0 && s1 == 0 && s2 == -1)
                    {
                        int v1 = addPointFast(vertex_map, bhash, border, p1, id1, idx);
                        int v0 = addPointFast(vertex_map, bhash, border, p0, id0, idx);
                        if (v1 != v0)
                            border_edges.emplace_back(v1 + 1, v0 + 1);
                    }
                }
            }
            else // different side
            {
                bool f0, f1, f2;
                vec3d pi0, pi1, pi2;
                f0 = plane.IntersectSegment(p0, p1, pi0);
                f1 = plane.IntersectSegment(p1, p2, pi1);
                f2 = plane.IntersectSegment(p2, p0, pi2);

                if (f0 && f1 && !f2)
                {
                    int f0_idx = addEdgePointFast(edge_map, bhash, border, pi0, id0, id1, idx);
                    int f1_idx = addEdgePointFast(edge_map, bhash, border, pi1, id1, id2, idx);
                    if (s1 == 1)
                    {
                        if (f1_idx != f0_idx)
                        {
                            border_edges.emplace_back(f1_idx + 1, f0_idx + 1); // border
                            pos_map[id1] = 1;
                            neg_map[id0] = 1;
                            neg_map[id2] = 1;
                            pos.triangles.push_back({id1, -1 * f1_idx - 1, -1 * f0_idx - 1}); // make sure it is not zero
                            neg.triangles.push_back({id0, -1 * f0_idx - 1, -1 * f1_idx - 1});
                            neg.triangles.push_back({-1 * f1_idx - 1, id2, id0});
                        }
                        else
                        {
                            neg_map[id0] = 1;
                            neg_map[id2] = 1;
                            neg.triangles.push_back({-1 * f1_idx - 1, id2, id0});
                        }
                    }
                    else
                    {
                        if (f0_idx != f1_idx)
                        {
                            border_edges.emplace_back(f0_idx + 1, f1_idx + 1); // border
                            neg_map[id1] = 1;
                            pos_map[id0] = 1;
                            pos_map[id2] = 1;
                            neg.triangles.push_back({id1, -1 * f1_idx - 1, -1 * f0_idx - 1});
                            pos.triangles.push_back({id0, -1 * f0_idx - 1, -1 * f1_idx - 1});
                            pos.triangles.push_back({-1 * f1_idx - 1, id2, id0});
                        }
                        else
                        {
                            pos_map[id0] = 1;
                            pos_map[id2] = 1;
                            pos.triangles.push_back({-1 * f1_idx - 1, id2, id0});
                        }
                    }
                }
                else if (f1 && f2 && !f0)
                {
                    int f1_idx = addEdgePointFast(edge_map, bhash, border, pi1, id1, id2, idx);
                    int f2_idx = addEdgePointFast(edge_map, bhash, border, pi2, id2, id0, idx);
                    if (s2 == 1)
                    {
                        if (f2_idx != f1_idx)
                        {
                            border_edges.emplace_back(f2_idx + 1, f1_idx + 1);
                            pos_map[id2] = 1;
                            neg_map[id0] = 1;
                            neg_map[id1] = 1;
                            pos.triangles.push_back({id2, -1 * f2_idx - 1, -1 * f1_idx - 1});
                            neg.triangles.push_back({id0, -1 * f1_idx - 1, -1 * f2_idx - 1});
                            neg.triangles.push_back({-1 * f1_idx - 1, id0, id1});
                        }
                        else
                        {
                            neg_map[id0] = 1;
                            neg_map[id1] = 1;
                            neg.triangles.push_back({-1 * f1_idx - 1, id0, id1});
                        }
                    }
                    else
                    {
                        if (f1_idx != f2_idx)
                        {
                            border_edges.emplace_back(f1_idx + 1, f2_idx + 1);
                            neg_map[id2] = 1;
                            pos_map[id0] = 1;
                            pos_map[id1] = 1;
                            neg.triangles.push_back({id2, -1 * f2_idx - 1, -1 * f1_idx - 1});
                            pos.triangles.push_back({id0, -1 * f1_idx - 1, -1 * f2_idx - 1});
                            pos.triangles.push_back({-1 * f1_idx - 1, id0, id1});
                        }
                        else
                        {
                            pos_map[id0] = 1;
                            pos_map[id1] = 1;
                            pos.triangles.push_back({-1 * f1_idx - 1, id0, id1});
                        }
                    }
                }
                else if (f2 && f0 && !f1)
                {
                    int f2_idx = addEdgePointFast(edge_map, bhash, border, pi2, id2, id0, idx);
                    int f0_idx = addEdgePointFast(edge_map, bhash, border, pi0, id0, id1, idx);
                    if (s0 == 1)
                    {
                        if (f0_idx != f2_idx)
                        {
                            border_edges.emplace_back(f0_idx + 1, f2_idx + 1);
                            pos_map[id0] = 1;
                            neg_map[id1] = 1;
                            neg_map[id2] = 1;
                            pos.triangles.push_back({id0, -1 * f0_idx - 1, -1 * f2_idx - 1});
                            neg.triangles.push_back({id1, -1 * f2_idx - 1, -1 * f0_idx - 1});
                            neg.triangles.push_back({-1 * f2_idx - 1, id1, id2});
                        }
                        else
                        {
                            neg_map[id1] = 1;
                            neg_map[id2] = 1;
                            neg.triangles.push_back({-1 * f2_idx - 1, id1, id2});
                        }
                    }
                    else
                    {
                        if (f2_idx != f0_idx)
                        {
                            border_edges.emplace_back(f2_idx + 1, f0_idx + 1);
                            neg_map[id0] = 1;
                            pos_map[id1] = 1;
                            pos_map[id2] = 1;
                            neg.triangles.push_back({id0, -1 * f0_idx - 1, -1 * f2_idx - 1});
                            pos.triangles.push_back({id1, -1 * f2_idx - 1, -1 * f0_idx - 1});
                            pos.triangles.push_back({-1 * f2_idx - 1, id1, id2});
                        }
                        else
                        {
                            pos_map[id1] = 1;
                            pos_map[id2] = 1;
                            pos.triangles.push_back({-1 * f2_idx - 1, id1, id2});
                        }
                    }
                }
                else if (f0 && f1 && f2)
                {
                    int corner;
                    if (s0 == 0 || (s0 != 0 && s1 != 0 && s2 != 0 && SamePointDetect(pi0, pi2)))
                        corner = 0;
                    else if (s1 == 0 || (s0 != 0 && s1 != 0 && s2 != 0 && SamePointDetect(pi0, pi1)))
                        corner = 1;
                    else if (s2 == 0 || (s0 != 0 && s1 != 0 && s2 != 0 && SamePointDetect(pi1, pi2)))
                        corner = 2;
                    else
                    {
                        double d0 = fabs(p0[0] * plane.a + p0[1] * plane.b + p0[2] * plane.c + plane.d);
                        double d1 = fabs(p1[0] * plane.a + p1[1] * plane.b + p1[2] * plane.c + plane.d);
                        double d2 = fabs(p2[0] * plane.a + p2[1] * plane.b + p2[2] * plane.c + plane.d);
                        corner = (d0 <= d1 && d0 <= d2) ? 0 : ((d1 <= d2) ? 1 : 2);
                    }

                    if (corner == 0) // intersect at p0
                    {
                        int f0_idx = addPointFast(vertex_map, bhash, border, p0, id0, idx);
                        edge_map.set(StampedEdgeMap<int>::pack_undirected(id0, id1), f0_idx);
                        edge_map.set(StampedEdgeMap<int>::pack_undirected(id2, id0), f0_idx);

                        int f1_idx = addEdgePointFast(edge_map, bhash, border, pi1, id1, id2, idx);
                        if (s1 == 1)
                        {
                            if (f1_idx != f0_idx)
                            {
                                border_edges.emplace_back(f1_idx + 1, f0_idx + 1);
                                pos_map[id1] = 1;
                                neg_map[id2] = 1;
                                pos.triangles.push_back({id1, -1 * f1_idx - 1, -1 * f0_idx - 1});
                                neg.triangles.push_back({id2, -1 * f0_idx - 1, -1 * f1_idx - 1});
                            }
                        }
                        else
                        {
                            if (f0_idx != f1_idx)
                            {
                                border_edges.emplace_back(f0_idx + 1, f1_idx + 1);
                                neg_map[id1] = 1;
                                pos_map[id2] = 1;
                                neg.triangles.push_back({id1, -1 * f1_idx - 1, -1 * f0_idx - 1});
                                pos.triangles.push_back({id2, -1 * f0_idx - 1, -1 * f1_idx - 1});
                            }
                        }
                    }
                    else if (corner == 1) // intersect at p1
                    {
                        int f1_idx = addPointFast(vertex_map, bhash, border, p1, id1, idx);
                        edge_map.set(StampedEdgeMap<int>::pack_undirected(id0, id1), f1_idx);
                        edge_map.set(StampedEdgeMap<int>::pack_undirected(id1, id2), f1_idx);

                        int f2_idx = addEdgePointFast(edge_map, bhash, border, pi2, id2, id0, idx);
                        if (s0 == 1)
                        {
                            if (f1_idx != f2_idx)
                            {
                                border_edges.emplace_back(f1_idx + 1, f2_idx + 1);
                                pos_map[id0] = 1;
                                neg_map[id2] = 1;
                                pos.triangles.push_back({id0, -1 * f1_idx - 1, -1 * f2_idx - 1});
                                neg.triangles.push_back({id2, -1 * f2_idx - 1, -1 * f1_idx - 1});
                            }
                        }
                        else
                        {
                            if (f2_idx != f1_idx)
                            {
                                border_edges.emplace_back(f2_idx + 1, f1_idx + 1);
                                neg_map[id0] = 1;
                                pos_map[id2] = 1;
                                neg.triangles.push_back({id0, -1 * f1_idx - 1, -1 * f2_idx - 1});
                                pos.triangles.push_back({id2, -1 * f2_idx - 1, -1 * f1_idx - 1});
                            }
                        }
                    }
                    else // intersect at p2
                    {
                        int f1_idx = addPointFast(vertex_map, bhash, border, p2, id2, idx);
                        edge_map.set(StampedEdgeMap<int>::pack_undirected(id1, id2), f1_idx);
                        edge_map.set(StampedEdgeMap<int>::pack_undirected(id2, id0), f1_idx);

                        int f0_idx = addEdgePointFast(edge_map, bhash, border, pi0, id0, id1, idx);
                        if (s0 == 1)
                        {
                            if (f0_idx != f1_idx)
                            {
                                border_edges.emplace_back(f0_idx + 1, f1_idx + 1);
                                pos_map[id0] = 1;
                                neg_map[id1] = 1;
                                pos.triangles.push_back({id0, -1 * f0_idx - 1, -1 * f1_idx - 1});
                                neg.triangles.push_back({id1, -1 * f1_idx - 1, -1 * f0_idx - 1});
                            }
                        }
                        else
                        {
                            if (f1_idx != f0_idx)
                            {
                                border_edges.emplace_back(f1_idx + 1, f0_idx + 1);
                                neg_map[id0] = 1;
                                pos_map[id1] = 1;
                                neg.triangles.push_back({id0, -1 * f0_idx - 1, -1 * f1_idx - 1});
                                pos.triangles.push_back({id1, -1 * f1_idx - 1, -1 * f0_idx - 1});
                            }
                        }
                    }
                }
            }
        }

        if (border.size() > 2)
        {
            int oriN = (int)border.size();
            short flag = Triangulation(border, border_edges, border_triangles, plane);
            if (flag == 0)
                RemoveOutlierTrianglesFast(border, overlap, border_edges, border_triangles, oriN, border_map, final_border, final_triangles);
            else if (flag == 1)
                final_border = border; // remember to fill final_border with border!
            else
                return false; // clip failed

            cut_area = 0;
        }
        else
        {
            final_border = border; // remember to fill final_border with border!
            cut_area = -10;
        }

        // original points in two parts
        double pos_x_min = INF, pos_x_max = -INF, pos_y_min = INF, pos_y_max = -INF, pos_z_min = INF, pos_z_max = -INF;
        double neg_x_min = INF, neg_x_max = -INF, neg_y_min = INF, neg_y_max = -INF, neg_z_min = INF, neg_z_max = -INF;

        int pos_idx = 0, neg_idx = 0;
        pos_proj.resize(N);
        neg_proj.resize(N);
        pos.points.reserve(N / 2 + final_border.size() + 32);
        neg.points.reserve(N / 2 + final_border.size() + 32);
        for (int i = 0; i < N; i++)
        {
            if (pos_map[i])
            {
                const vec3d &pt = mesh.points[i];
                pos.points.push_back(pt);
                pos_proj[i] = ++pos_idx; // 0 means not exist, so all plus 1

                pos_x_min = min(pos_x_min, pt[0]);
                pos_x_max = max(pos_x_max, pt[0]);
                pos_y_min = min(pos_y_min, pt[1]);
                pos_y_max = max(pos_y_max, pt[1]);
                pos_z_min = min(pos_z_min, pt[2]);
                pos_z_max = max(pos_z_max, pt[2]);
            }
            if (neg_map[i])
            {
                const vec3d &pt = mesh.points[i];
                neg.points.push_back(pt);
                neg_proj[i] = ++neg_idx;

                neg_x_min = min(neg_x_min, pt[0]);
                neg_x_max = max(neg_x_max, pt[0]);
                neg_y_min = min(neg_y_min, pt[1]);
                neg_y_max = max(neg_y_max, pt[1]);
                neg_z_min = min(neg_z_min, pt[2]);
                neg_z_max = max(neg_z_max, pt[2]);
            }
        }

        int pos_N = (int)pos.points.size(), neg_N = (int)neg.points.size();

        // border points & triangles
        for (int i = 0; i < (int)final_border.size(); i++)
        {
            const vec3d &pt = final_border[i];
            pos.points.push_back(pt);
            neg.points.push_back(pt);

            pos_x_min = min(pos_x_min, pt[0]);
            pos_x_max = max(pos_x_max, pt[0]);
            pos_y_min = min(pos_y_min, pt[1]);
            pos_y_max = max(pos_y_max, pt[1]);
            pos_z_min = min(pos_z_min, pt[2]);
            pos_z_max = max(pos_z_max, pt[2]);

            neg_x_min = min(neg_x_min, pt[0]);
            neg_x_max = max(neg_x_max, pt[0]);
            neg_y_min = min(neg_y_min, pt[1]);
            neg_y_max = max(neg_y_max, pt[1]);
            neg_z_min = min(neg_z_min, pt[2]);
            neg_z_max = max(neg_z_max, pt[2]);
        }
        pos.bbox[0] = pos_x_min;
        pos.bbox[1] = pos_x_max;
        pos.bbox[2] = pos_y_min;
        pos.bbox[3] = pos_y_max;
        pos.bbox[4] = pos_z_min;
        pos.bbox[5] = pos_z_max;

        neg.bbox[0] = neg_x_min;
        neg.bbox[1] = neg_x_max;
        neg.bbox[2] = neg_y_min;
        neg.bbox[3] = neg_y_max;
        neg.bbox[4] = neg_z_min;
        neg.bbox[5] = neg_z_max;

        // triangles
        for (int i = 0; i < (int)pos.triangles.size(); i++)
        {
            vec3i &t = pos.triangles[i];
            t[0] = (t[0] >= 0) ? (pos_proj[t[0]] - 1) : (-t[0] + pos_N - 1);
            t[1] = (t[1] >= 0) ? (pos_proj[t[1]] - 1) : (-t[1] + pos_N - 1);
            t[2] = (t[2] >= 0) ? (pos_proj[t[2]] - 1) : (-t[2] + pos_N - 1);
        }
        for (int i = 0; i < (int)neg.triangles.size(); i++)
        {
            vec3i &t = neg.triangles[i];
            t[0] = (t[0] >= 0) ? (neg_proj[t[0]] - 1) : (-t[0] + neg_N - 1);
            t[1] = (t[1] >= 0) ? (neg_proj[t[1]] - 1) : (-t[1] + neg_N - 1);
            t[2] = (t[2] >= 0) ? (neg_proj[t[2]] - 1) : (-t[2] + neg_N - 1);
        }

        pos.triangles.reserve(pos.triangles.size() + final_triangles.size());
        neg.triangles.reserve(neg.triangles.size() + final_triangles.size());
        for (int i = 0; i < (int)final_triangles.size(); i++)
        {
            int b0 = border_map[final_triangles[i][0]] - 1;
            int b1 = border_map[final_triangles[i][1]] - 1;
            int b2 = border_map[final_triangles[i][2]] - 1;
            pos.triangles.push_back({pos_N + b0, pos_N + b1, pos_N + b2});
            neg.triangles.push_back({neg_N + b2, neg_N + b1, neg_N + b0});
        }

        return true;
    }
}
