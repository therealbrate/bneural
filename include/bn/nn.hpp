#pragma once
#include <bits/stdc++.h>
#include "layer.hpp"

namespace bn {

class Sequential {
public:
    std::vector<Layer> layers;

    void add(Layer layer) {
        layers.push_back(layer);
    }

    Tensor forward(Tensor x) {
        Tensor out = x;

        for (auto& layer : layers)
            out = layer.forward(out);
        
        return out;
    }

    Tensor backward(const Tensor& grad) {
        Tensor cur = grad;

        for (int i = layers.size() - 1; i>=0; --i)
            cur = layers[i].backward(cur);
        
        return cur;
    }
};

}