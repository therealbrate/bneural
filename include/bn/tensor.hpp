#pragma once
#include <bits/stdc++.h>
#include <cassert>

namespace bn {

class Tensor {
    public:
        std::vector<float> data;
        std::vector<size_t> shape;

        Tensor() : data(), shape() {}

        Tensor(const std::vector<size_t>& shape, float val = 0.0f) {
            this->shape = shape;

            size_t n = 1;

            for (size_t dim : shape) n *= dim;

            data.resize(n, val);
        }

        size_t size() const {
            return data.size();
        }

        size_t ndim() const {
            return shape.size();
        }

        std::vector<size_t> unravel_index(size_t i) const {
            assert(i < size());

            std::vector<size_t> indices(ndim());

            for (size_t d = ndim(); d --> 0;) {
                indices[d] = i % shape[d];
                i /= shape[d];
            }

            return indices;
        }

        size_t index(const std::vector<size_t>& indices) const {
            assert(indices.size() == shape.size());

            size_t pos = 0;

            for (size_t i = 0; i < shape.size(); ++i) {
                assert(indices[i] < shape[i]);
                pos = pos * shape[i] + indices[i];
            }
            
            return pos;
        }

        float& operator()(const std::vector<size_t>& indices) {
            return data[index(indices)];
        }

        // const index
        const float& operator()(const std::vector<size_t>& indices) const {
            return data[index(indices)];
        }
};

}