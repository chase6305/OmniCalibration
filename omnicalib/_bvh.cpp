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

namespace {
using Index = std::int64_t;
constexpr char capsule_name[] = "omnicalib._bvh.Tree";
constexpr size_t leaf_size = 16;

struct Point {
    double x, y, z;
    Point operator+(Point b) const { return {x + b.x, y + b.y, z + b.z}; }
    Point operator-(Point b) const { return {x - b.x, y - b.y, z - b.z}; }
    Point operator*(double t) const { return {x * t, y * t, z * t}; }
    double dot(Point b) const { return x * b.x + y * b.y + z * b.z; }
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
        return lo.x <= b.hi.x && lo.y <= b.hi.y && lo.z <= b.hi.z &&
               hi.x >= b.lo.x && hi.y >= b.lo.y && hi.z >= b.lo.z;
    }
    double center_sum(int axis) const { return lo.component(axis) + hi.component(axis); }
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
        if (*format == '=' || *format == '@') ++format;
        if (std::strcmp(format, "d") || view.itemsize != 8 ||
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
};

struct Tree {
    struct Face { Box bounds; Index id; };
    // In preorder the left child is always the next node. Internal nodes
    // have count zero and store their right child in first.
    struct Node { Box bounds; size_t first, count; };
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
        for (size_t i = first + 1; i < first + count; ++i) {
            bounds.extend(faces[i].bounds.lo);
            bounds.extend(faces[i].bounds.hi);
        }
        const size_t pos = nodes.size();
        nodes.push_back({bounds, first, count});
        if (count <= leaf_size) return;

        const Point extent = bounds.hi - bounds.lo;
        const int axis = extent.x >= extent.y && extent.x >= extent.z ? 0 :
                         extent.y >= extent.z ? 1 : 2;
        auto begin = faces.begin() + first;
        std::nth_element(begin, begin + count / 2, begin + count,
                         [axis](const Face& a, const Face& b) {
                             return a.bounds.center_sum(axis) < b.bounds.center_sum(axis);
                         });
        split(first, count / 2);
        nodes[pos].first = nodes.size();
        nodes[pos].count = 0;
        split(first + count / 2, count - count / 2);
    }

    void search(size_t pos, Point point, const Box& box, double tol, Hit& hit) const {
        const auto& node = nodes[pos];
        if (!box.overlaps(node.bounds)) return;
        if (!node.count) {
            search(pos + 1, point, box, tol, hit);
            search(node.first, point, box, tol, hit);
            return;
        }
        for (size_t i = node.first; i < node.first + node.count; ++i) {
            const auto& face = faces[i];
            if (!box.overlaps(face.bounds)) continue;
            const auto t = triangles.read<Triangle>(face.id);
            const Point projected = t.closest(point, tol);
            const Point delta = projected - point;
            const double squared = delta.dot(delta);
            if (std::isnan(squared)) {
                // Propagate an undefined projection just like a minimum
                // over all candidate distances, even across leaf boundaries.
                hit.squared = squared;
                return;
            }
            if (squared < hit.squared || (squared == hit.squared &&
                                          (hit.id < 0 || face.id < hit.id))) {
                hit.squared = squared;
                hit.point = projected;
                hit.id = face.id;
            }
        }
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
    PyObject *capsule, *positions, *bounds;
    double tol;
    if (!PyArg_ParseTuple(args, "OOOd:project", &capsule, &positions, &bounds, &tol)) return nullptr;
    const auto* tree = static_cast<Tree*>(PyCapsule_GetPointer(capsule, capsule_name));
    if (!tree) return nullptr;
    Array points, boxes;
    if (!points.acquire(positions, {3}) || !boxes.acquire(bounds, {6})) return nullptr;
    const Py_ssize_t n = points.size();
    if (n != boxes.size()) {
        PyErr_SetString(PyExc_ValueError, "Expected one search box per point");
        return nullptr;
    }
    // Return three independent writable buffers. Their sizes are bounded by
    // the size of the input boxes, even when every face intersects every row.
    PyObject* result = PyTuple_New(3);
    if (!result) return nullptr;
    char* outputs[3];
    for (int j = 0; j < 3; ++j) {
        PyObject* buffer = PyByteArray_FromStringAndSize(nullptr, n * (j == 0 ? 24 : 8));
        if (!buffer) {
            Py_DECREF(result);
            return nullptr;
        }
        outputs[j] = PyByteArray_AS_STRING(buffer);
        PyTuple_SET_ITEM(result, j, buffer);
    }
    bool valid = true;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < n; ++i) {
        Hit hit;
        tree->search(0, points.read<Point>(i), boxes.read<Box>(i), tol, hit);
        if (std::isnan(hit.squared)) {
            valid = false;
            break;
        }
        std::memcpy(outputs[0] + i * sizeof(Point), &hit.point, sizeof(Point));
        std::memcpy(outputs[1] + i * sizeof(double), &hit.squared, sizeof(double));
        std::memcpy(outputs[2] + i * sizeof(Index), &hit.id, sizeof(Index));
    }
    Py_END_ALLOW_THREADS
    if (!valid) {
        Py_DECREF(result);
        PyErr_SetString(PyExc_ValueError, "Undefined triangle projection");
        return nullptr;
    }
    return result;
}

PyMethodDef methods[] = {
    {"build", build, METH_O, "Index a contiguous (N,3,3) array of static triangles."},
    {"project", project, METH_VARARGS, "Return nearest points, squared distances and face IDs."},
    {nullptr, nullptr, 0, nullptr}
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_bvh", nullptr, -1, methods};
}  // namespace

PyMODINIT_FUNC PyInit__bvh() {
    PyObject* result = PyModule_Create(&module);
    if (result && PyModule_AddStringConstant(result, "source_sha256", BVH_SOURCE_SHA256) < 0) {
        Py_DECREF(result);
        return nullptr;
    }
    return result;
}
