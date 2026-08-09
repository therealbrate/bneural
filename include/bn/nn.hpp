#pragma once
#include <bits/stdc++.h>
#include "tensor.hpp"
#include "layer.hpp"
#include "activ.hpp"
#include "loss.hpp"
#include "optim.hpp"
#include "metrics.hpp"

namespace bn {

class Sequential {
public:
    std::vector<Layer> layers;

    void add(Layer layer) {
        layers.push_back(std::move(layer));
    }

    Tensor forward(Tensor x) {
        Tensor out = x;

        for (auto& layer : layers)
            out = layer.forward(out);

        return out;
    }

    // backward pass: returns the (param, gradient) pairs for the whole model
    GradList backward(const Tensor& up_grad) {
        GradList grads;
        Tensor cur = up_grad;

        for (size_t i = layers.size(); i --> 0;) {
            auto r = layers[i].backward(cur);   // {dx, grads}

            for (size_t k = 0; k < r.second.size(); ++k)
                grads.push_back({layers[i].param[k].get(), std::move(r.second[k])});

            cur = std::move(r.first);
        }

        return grads;
    }

    float fit(const Tensor& X, const Tensor& Y, const Loss& loss, Optimizer& optimizer,
              size_t epochs, size_t print_every = 0, const Metric& metric = nullptr) {
        float last = 0.0f;

        for (size_t epoch = 0; epoch < epochs; ++epoch) {
            Tensor pred = forward(X);
            last = loss.forward(pred, Y);

            optimizer.step(backward(loss.backward(pred, Y)));

            if (print_every > 0 && (epoch % print_every == 0 || epoch == epochs - 1)) {
                std::cout << "epoch " << epoch << " loss " << last;
                if (metric) std::cout << " | metric " << metric(pred, Y);
                std::cout << "\n";
            }
        }

        return last;
    }
};

}
