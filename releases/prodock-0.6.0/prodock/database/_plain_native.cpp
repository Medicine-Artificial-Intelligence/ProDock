// CPython stable-ABI accelerator for the private bulk-input compatibility scan.
// Never calls user conversions, releases the GIL, changes records or writes SQL.
#define Py_LIMITED_API 0x030B0000
#include <Python.h>
#include <new>
#include <string>
#include <unordered_set>

namespace {
constexpr int max_depth = 128;
constexpr size_t memo_limit = 4096;
constexpr size_t work_limit = 1000000;

bool scalar(PyObject* value) {
    const auto type = Py_TYPE(value);
    return value == Py_None || type == &PyUnicode_Type || type == &PyBytes_Type
        || type == &PyLong_Type || type == &PyFloat_Type || type == &PyBool_Type;
}

bool container(PyObject* value) {
    const auto type = Py_TYPE(value);
    return type == &PyDict_Type || type == &PyList_Type || type == &PyTuple_Type;
}

struct Frame {
    PyObject* value;
    Py_ssize_t position;
    Py_ssize_t length;
    bool dictionary;
    bool list;
};

Frame make_frame(PyObject* object) {
    const bool dictionary = PyDict_CheckExact(object);
    const bool list = PyList_CheckExact(object);
    const Py_ssize_t length = dictionary ? 0 : list ? PyList_Size(object) : PyTuple_Size(object);
    return {object, 0, length, dictionary, list};
}

PyObject* is_plain(PyObject*, PyObject* value) {
    if (scalar(value)) Py_RETURN_TRUE;
    if (!container(value)) Py_RETURN_FALSE;
    try {
        Frame stack[max_depth];
        stack[0] = make_frame(value);
        int depth = 1;
        size_t work = 0;
        // Ordinary event trees fit here: avoid per-record heap allocations.
        PyObject* small_completed[32];
        size_t small_count = 0;
        bool large_memo = false;
        std::unordered_set<PyObject*> completed;
        while (depth) {
            // Very large individual trees use the ordered scalar import path.
            // No Python signal callbacks run while borrowed references are held.
            if (++work > work_limit) Py_RETURN_FALSE;
            auto& frame = stack[depth - 1];
            PyObject* child = nullptr;
            bool available;
            if (frame.dictionary) {
                PyObject* key = nullptr;
                available = PyDict_Next(frame.value, &frame.position, &key, &child);
                if (available && !scalar(key)) Py_RETURN_FALSE;
            } else {
                available = frame.position < frame.length;
                if (available) {
                    child = frame.list ? PyList_GetItem(frame.value, frame.position)
                                       : PyTuple_GetItem(frame.value, frame.position);
                    ++frame.position;
                    if (!child) return nullptr;
                }
            }
            if (!available) {
                if (!large_memo && small_count < 32) {
                    small_completed[small_count++] = frame.value;
                } else {
                    if (!large_memo) {
                        completed.reserve(64);
                        completed.insert(small_completed, small_completed + small_count);
                        large_memo = true;
                    }
                    if (completed.size() < memo_limit) completed.insert(frame.value);
                }
                --depth;
                continue;
            }
            if (scalar(child)) continue;
            if (!container(child)) Py_RETURN_FALSE;
            for (int i = 0; i < depth; ++i) {
                if (stack[i].value == child) Py_RETURN_FALSE;
            }
            bool seen = large_memo && completed.find(child) != completed.end();
            if (!large_memo) {
                for (size_t i = 0; i < small_count; ++i) {
                    if (small_completed[i] == child) { seen = true; break; }
                }
            }
            if (seen) continue;
            if (depth >= max_depth) Py_RETURN_FALSE;
            stack[depth++] = make_frame(child);
        }
        Py_RETURN_TRUE;
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "Native input compatibility scan failed");
        return nullptr;
    }
}

// Exact default-JSON spelling for ordinary signed-64-bit atom-index arrays.
// Unsupported values return None; Python retains its original encoder/errors.
PyObject* encode_indices(PyObject*, PyObject* value) {
    const bool list = PyList_CheckExact(value);
    if (!list && !PyTuple_CheckExact(value)) Py_RETURN_NONE;
    const Py_ssize_t length = list ? PyList_Size(value) : PyTuple_Size(value);
    if (length > 4096) Py_RETURN_NONE;
    try {
        std::string result;
        result.reserve(static_cast<size_t>(length) * 4 + 2);
        result += '[';
        for (Py_ssize_t i = 0; i < length; ++i) {
            PyObject* item = list ? PyList_GetItem(value, i) : PyTuple_GetItem(value, i);
            if (!item) return nullptr;
            if (Py_TYPE(item) != &PyLong_Type) Py_RETURN_NONE;
            const long long number = PyLong_AsLongLong(item);
            if (number == -1 && PyErr_Occurred()) {
                if (PyErr_ExceptionMatches(PyExc_OverflowError)) { PyErr_Clear(); Py_RETURN_NONE; }
                return nullptr;
            }
            if (i) result += ", ";
            result += std::to_string(number);
        }
        result += ']';
        return PyUnicode_FromStringAndSize(result.data(), static_cast<Py_ssize_t>(result.size()));
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "Native atom-index encoding failed");
        return nullptr;
    }
}

PyMethodDef methods[] = {
    {"is_plain", is_plain, METH_O, "Inspect exact builtin trees without invoking user code."},
    {"encode_indices", encode_indices, METH_O, "Encode ordinary int64 arrays exactly, or return None."},
    {nullptr, nullptr, 0, nullptr}
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_plain_native", nullptr, -1, methods,
                      nullptr, nullptr, nullptr, nullptr};
}

PyMODINIT_FUNC PyInit__plain_native() { return PyModule_Create(&module); }
