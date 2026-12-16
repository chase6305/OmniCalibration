// Single-threaded, static bounding volume hierarchy for link-local ICP.
// The point/triangle projection follows trimesh 4.12.2 triangles.closest_point
// (Real-Time Collision Detection, section 5.1.5). Preserve its predicate order,
// tolerances and floating-point evaluation order, including for tiny triangles.
/*
The MIT License (MIT)

Copyright (c) 2023 Michael Dawson-Haggerty

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <limits>
#include <memory>
#include <vector>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define OMNICALIB_SSE2
#endif

namespace {
using Index = std::int64_t;
constexpr char capsule_name[] = "omnicalib._bvh.Tree";
constexpr size_t leaf_size = 32;

struct Point {
    double x, y, z;
    Point operator+(Point b) const { return {x + b.x, y + b.y, z + b.z}; }
    Point operator-(Point b) const { return {x - b.x, y - b.y, z - b.z}; }
    Point operator*(double t) const { return {x * t, y * t, z * t}; }
    double dot(Point b) const { return x * b.x + y * b.y + z * b.z; }
    double squared_norm() const { return dot(*this); }
    double component(int axis) const { return axis == 0 ? x : axis == 1 ? y : z; }
    bool finite() const { return std::isfinite(x) && std::isfinite(y) && std::isfinite(z); }
};

struct Box {
    Point lo, hi;
    void extend(Point p) {
        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
    }
    bool overlaps(const Box& b) const {
        // Evaluate all six inclusive comparisons without a branch per plane.
        // Pack x and y together, then check the two z limits as a pair.
#ifdef OMNICALIB_SSE2
        const auto lower = _mm_cmple_pd(_mm_set_pd(lo.y, lo.x), _mm_set_pd(b.hi.y, b.hi.x));
        const auto upper = _mm_cmple_pd(_mm_set_pd(b.lo.y, b.lo.x), _mm_set_pd(hi.y, hi.x));
        const auto z = _mm_cmple_pd(_mm_set_pd(lo.z, b.lo.z), _mm_set_pd(b.hi.z, hi.z));
        return _mm_movemask_pd(_mm_and_pd(_mm_and_pd(lower, upper), z)) == 3;
#else
        return (lo.x <= b.hi.x) & (lo.y <= b.hi.y) & (lo.z <= b.hi.z) &
               (b.lo.x <= hi.x) & (b.lo.y <= hi.y) & (b.lo.z <= hi.z);
#endif
    }
    double distance(Point p) const {
        const Point delta{std::max({lo.x - p.x, p.x - hi.x, 0.0}),
                          std::max({lo.y - p.y, p.y - hi.y, 0.0}),
                          std::max({lo.z - p.z, p.z - hi.z, 0.0})};
        return std::sqrt(delta.squared_norm());
    }
    Point center() const { return lo * 0.5 + hi * 0.5; }
};

struct Triangle {
    Point a, b, c;
    Point closest(Point p, double tol) const {
        const Point ab = b - a, ac = c - a, ap = p - a;
        const double d1 = ab.dot(ap), d2 = ac.dot(ap);
        if (d1 < tol && d2 < tol) return a;

        const Point bp = p - b;
        const double d3 = ab.dot(bp), d4 = ac.dot(bp);
        if (d3 > -tol && d4 <= d3) return b;

        const double vc = d1 * d4 - d3 * d2;
        if (vc < tol && d1 > -tol && d3 < tol) return a + ab * (d1 / (d1 - d3));

        const Point cp = p - c;
        const double d5 = ab.dot(cp), d6 = ac.dot(cp);
        if (d6 > -tol && d5 <= d6) return c;

        const double vb = d5 * d2 - d1 * d6;
        if (vb < tol && d2 > -tol && d6 < tol) return a + ac * (d2 / (d2 - d6));

        const double va = d3 * d6 - d5 * d4;
        if (va < tol && d4 - d3 > -tol && d5 - d6 > -tol) {
            const double d43 = d4 - d3;
            return b + (c - b) * (d43 / (d43 + (d5 - d6)));
        }
        const double inv = 1.0 / (va + vb + vc);
        return a + ab * (vb * inv) + ac * (vc * inv);
    }
};

static_assert(sizeof(Point) == 24 && sizeof(Box) == 48 && sizeof(Triangle) == 72,
              "The accelerator needs packed float64 coordinates");

// Hold each Python export for exactly as long as its data are needed. Copy
// individual records with memcpy so even unaligned input views are valid.
struct Array {
    Py_buffer view{};
    Array() = default;
    Array(const Array&) = delete;
    Array& operator=(const Array&) = delete;
    ~Array() { PyBuffer_Release(&view); }
    bool acquire(PyObject* obj, std::initializer_list<Py_ssize_t> shape) {
        if (PyObject_GetBuffer(obj, &view, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) return false;
        const char* format = view.format;
        if (format && (*format == '=' || *format == '@')) ++format;
        if (!format || std::strcmp(format, "d") || view.itemsize != 8 || !view.shape ||
            view.ndim != static_cast<int>(shape.size() + 1) ||
            !std::equal(shape.begin(), shape.end(), view.shape + 1)) {
            PyErr_SetString(PyExc_ValueError, "Expected contiguous float64 geometry of known shape");
            return false;
        }
        return true;
    }
    Py_ssize_t size() const { return view.shape[0]; }
    template<class T> T read(size_t i) const {
        T result;
        std::memcpy(&result, static_cast<const char*>(view.buf) + i * sizeof(T), sizeof(T));
        return result;
    }
};

struct Hit {
    double squared = std::numeric_limits<double>::infinity();
    Index id = -1;
    Point point{NAN, NAN, NAN};
    const Box* bounds = nullptr;
};

struct Query {
    Point point;
    double vertex_squared;
    Box box;
    Hit hit;

    Query(Point p, double limit) : point(p), vertex_squared(limit * limit) { shrink(limit); }

    void shrink(double distance) {
        const double r = distance + 1e-10;
        const Point radius{r, r, r};
        box = {point - radius, point + radius};
    }

    void visit(const Triangle& t) {
        // Every referenced vertex closer than our current limit belongs
        // to a face overlapping the current box. Thus the final box has
        // exactly the nearest-vertex cap, even without a second index.
        const double nearest = std::min({(t.a - point).squared_norm(),
                                         (t.b - point).squared_norm(),
                                         (t.c - point).squared_norm()});
        if (nearest < vertex_squared) {
            vertex_squared = nearest;
            shrink(std::sqrt(nearest));
        }
    }
};

struct Tree {
    struct Face { Box bounds; Index id; };
    // In preorder the left child is always the next node. Internal nodes
    // have count zero and store their right child in first.
    struct Node { Box bounds; size_t first, count; int axis; double pivot; };
    Array triangles;
    std::vector<Face> faces;
    std::vector<Node> nodes;

    bool build(PyObject* data) {
        if (!triangles.acquire(data, {3, 3})) return false;
        if (!triangles.size()) {
            PyErr_SetString(PyExc_ValueError, "Expected nonempty triangles");
            return false;
        }
        faces.reserve(triangles.size());
        for (Index i = 0; i < triangles.size(); ++i) {
            const auto t = triangles.read<Triangle>(i);
            if (!t.a.finite() || !t.b.finite() || !t.c.finite()) {
                PyErr_SetString(PyExc_ValueError, "Expected finite triangle coordinates");
                return false;
            }
            Box bounds{t.a, t.a};
            bounds.extend(t.b);
            bounds.extend(t.c);
            faces.push_back({bounds, i});
        }
        nodes.reserve(4 * faces.size() / leaf_size + 1);
        split(0, faces.size());
        return true;
    }

    void split(size_t first, size_t count) {
        Box bounds = faces[first].bounds;
        Box centers{bounds.center(), bounds.center()};
        for (size_t i = first + 1; i < first + count; ++i) {
            bounds.extend(faces[i].bounds.lo);
            bounds.extend(faces[i].bounds.hi);
            centers.extend(faces[i].bounds.center());
        }
        const size_t pos = nodes.size();
        nodes.push_back({bounds, first, count, 0, 0.0});
        if (count <= leaf_size) return;

        // Split by face centers so a few long triangles do not determine
        // every split. A median fallback bounds depth on clustered meshes.
        const Point extent = centers.hi - centers.lo;
        const int axis = extent.x >= extent.y && extent.x >= extent.z ? 0 :
                         extent.y >= extent.z ? 1 : 2;
        auto value = [axis](const Face& f) { return f.bounds.center().component(axis); };
        auto begin = faces.begin() + first;
        auto end = begin + count;
        double pivot = centers.center().component(axis);
        size_t left = std::partition(begin, end, [&](const Face& f) {
            return value(f) < pivot;
        }) - begin;
        if (std::min(left, count - left) <= count / 16) {
            left = count / 2;
            std::nth_element(begin, begin + left, end, [&](const Face& a, const Face& b) {
                return value(a) < value(b);
            });
            pivot = value(faces[first + left]);
        }
        split(first, left);
        nodes[pos].first = nodes.size();
        nodes[pos].count = 0;
        nodes[pos].axis = axis;
        nodes[pos].pivot = pivot;
        split(first + left, count - left);
    }

    void search(size_t pos, Query& query, double tol) const {
        const auto& node = nodes[pos];
        if (!query.box.overlaps(node.bounds)) return;
        if (!node.count) {
            size_t a = pos + 1, b = node.first;
            if (query.point.component(node.axis) > node.pivot) std::swap(a, b);
            search(a, query, tol);
            search(b, query, tol);
            return;
        }
        auto& hit = query.hit;
        for (size_t i = node.first; i < node.first + node.count; ++i) {
            const auto& face = faces[i];
            if (!query.box.overlaps(face.bounds)) continue;
            const auto t = triangles.read<Triangle>(face.id);
            query.visit(t);
            const Point projected = t.closest(query.point, tol);
            const double squared = (projected - query.point).squared_norm();
            if (std::isnan(squared)) {
                hit.squared = squared;
                continue;
            }
            if (squared < hit.squared || (squared == hit.squared &&
                                          (hit.id < 0 || face.id < hit.id))) {
                hit.squared = squared;
                hit.point = projected;
                hit.id = face.id;
                hit.bounds = &face.bounds;
            }
        }
    }

    Hit project(Point point, double limit, double tol) const {
        Query query(point, limit);
        search(0, query, tol);
        // Early visits can see a superset of the final candidates. Rarely,
        // triangle tolerances let an excluded face win. Redo that row in
        // the final box instead of using a result the R-tree cannot see.
        const auto& hit = query.hit;
        if (std::isnan(hit.squared) || (hit.bounds && !query.box.overlaps(*hit.bounds))) {
            query.hit = Hit{};
            search(0, query, tol);
        }
        return query.hit;
    }
};

void destroy(PyObject* capsule) {
    delete static_cast<Tree*>(PyCapsule_GetPointer(capsule, capsule_name));
}

PyObject* build(PyObject*, PyObject* data) {
    try {
        std::unique_ptr<Tree> tree(new Tree());
        if (!tree->build(data)) return nullptr;
        PyObject* capsule = PyCapsule_New(tree.get(), capsule_name, destroy);
        if (capsule) tree.release();
        return capsule;
    } catch (const std::exception&) {
        return PyErr_NoMemory();
    }
}

PyObject* project(PyObject*, PyObject* args) {
    PyObject *capsule, *positions, *limits, *best_distances = nullptr;
    double tol;
    if (!PyArg_ParseTuple(args, "OOOd|O:project", &capsule, &positions, &limits, &tol,
                          &best_distances)) return nullptr;
    const auto* tree = static_cast<Tree*>(PyCapsule_GetPointer(capsule, capsule_name));
    if (!tree) return nullptr;
    Array points, radii, current;
    if (!points.acquire(positions, {3}) || !radii.acquire(limits, {}) ||
        (best_distances && !current.acquire(best_distances, {}))) return nullptr;
    const Py_ssize_t n = points.size();
    if (n != radii.size() || (best_distances && n != current.size())) {
        PyErr_SetString(PyExc_ValueError, "Expected one limit per point");
        return nullptr;
    }
    // Ordinary queries return one result per input. ICP passes the best
    // distance so far and gets only improvements, plus their original rows.
    constexpr Py_ssize_t widths[] = {sizeof(Point), sizeof(double), sizeof(Index), sizeof(Index)};
    const int fields = best_distances ? 4 : 3;
    PyObject* result = PyTuple_New(fields);
    if (!result) return nullptr;
    char* outputs[4];
    for (int j = 0; j < fields; ++j) {
        PyObject* buffer = PyByteArray_FromStringAndSize(nullptr, n * widths[j]);
        if (!buffer) {
            Py_DECREF(result);
            return nullptr;
        }
        outputs[j] = PyByteArray_AS_STRING(buffer);
        PyTuple_SET_ITEM(result, j, buffer);
    }
    bool valid = true;
    Py_ssize_t count = 0;
    Py_BEGIN_ALLOW_THREADS
    for (Index i = 0; i < n; ++i) {
        const Point p = points.read<Point>(i);
        const double limit = radii.read<double>(i);
        double best = std::numeric_limits<double>::infinity();
        if (best_distances) {
            best = current.read<double>(i);
            const double lower = tree->nodes.front().bounds.distance(p);
            if (!(lower < best && lower <= limit)) continue;
        }
        const Hit hit = tree->project(p, std::min(limit, best), tol);
        if (std::isnan(hit.squared)) {
            valid = false;
            break;
        }
        if (best_distances) {
            // A box hit can lie outside the requested radius. Compare
            // distances after sqrt so ties round exactly as in NumPy.
            const double distance = std::sqrt(hit.squared);
            if (!(distance < best && distance <= limit)) continue;
            std::memcpy(outputs[3] + count * sizeof(Index), &i, sizeof(Index));
        }
        std::memcpy(outputs[0] + count * sizeof(Point), &hit.point, sizeof(Point));
        std::memcpy(outputs[1] + count * sizeof(double), &hit.squared, sizeof(double));
        std::memcpy(outputs[2] + count * sizeof(Index), &hit.id, sizeof(Index));
        ++count;
    }
    Py_END_ALLOW_THREADS
    if (!valid) {
        Py_DECREF(result);
        PyErr_SetString(PyExc_ValueError, "Undefined triangle projection");
        return nullptr;
    }
    if (count < n) {
        for (int j = 0; j < fields; ++j) {
            if (PyByteArray_Resize(PyTuple_GET_ITEM(result, j), count * widths[j]) < 0) {
                Py_DECREF(result);
                return nullptr;
            }
        }
    }
    return result;
}

PyMethodDef methods[] = {
    {"build", build, METH_O, "Index a contiguous (N,3,3) array of static triangles."},
    {"project", project, METH_VARARGS,
     "Return points, squared distances and face IDs. With current distances, compact "
     "improvements and append their source row IDs."},
    {nullptr, nullptr, 0, nullptr}
};
PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_bvh", nullptr, -1, methods, nullptr, nullptr, nullptr, nullptr
};
}  // namespace

PyMODINIT_FUNC PyInit__bvh() {
    PyObject* result = PyModule_Create(&module);
    if (result && PyModule_AddStringConstant(result, "source_sha256", BVH_SOURCE_SHA256) < 0) {
        Py_DECREF(result);
        return nullptr;
    }
    return result;
}
