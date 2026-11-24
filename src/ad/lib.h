// lib.h — composites written forward-only on the public ad::Tensor API.
#pragma once

#include <cmath>

#include "ad/api.h"

#define RMS_EPS 1e-6f
#define LN_EPS 1e-6f

namespace ad {

inline Tensor logsumexp(Tensor x, int axis = -1) {
    Tensor m = detach(amax(x, axis));
    return m + log(sum(exp(x - m), axis));
}
inline Tensor log_softmax(Tensor x, int axis = -1) { return x - logsumexp(x, axis); }
inline Tensor softmax(Tensor x, int axis = -1) {
    Tensor e = exp(x - detach(amax(x, axis)));
    return e / sum(e, axis);
}
inline Tensor masked_log_softmax(Tensor x, Tensor mask, int axis = -1) {
    Tensor in = mask != 0.0, xm = where(in, x, 0.0);
    Tensor m = detach(masked_max(xm, in, axis));
    Tensor lse = m + log(masked_sum(exp(xm - m), in, axis));
    return where(in, xm - lse, 0.0);
}
inline Tensor masked_softmax(Tensor x, Tensor mask, int axis = -1) {
    Tensor in = mask != 0.0, xm = where(in, x, 0.0);
    Tensor e = where(in, exp(xm - detach(masked_max(xm, in, axis))), 0.0);
    Tensor z = sum(e, axis);
    return where(in, e / where(z > 0.0, z, 1.0), 0.0);
}
inline Tensor relu(Tensor x) { return max(x, 0.0); }
inline Tensor rmsnorm(Tensor x) { return x * rsqrt(mean(sq(x)) + RMS_EPS); }
inline Tensor layernorm(Tensor x) {
    Tensor c = x - mean(x);
    return c * rsqrt(mean(sq(c)) + LN_EPS);
}
inline Tensor symlog(Tensor x) { return sign(x) * log1p(abs(x)); }
inline Tensor symexp(Tensor x) { return sign(x) * expm1(abs(x)); }
inline Tensor softplus(Tensor x) { return max(x, 0.0) + log1p(exp(-abs(x))); }

inline Tensor at_index(Tensor x, Tensor idx) {
    Shape s = x.shape(), is, o;
    is.rank = s.rank, is.d[0] = idx.shape().numel();
    Tensor v = gather(x, 1, idx.reshape(is));
    if (s.rank == 2) return v;
    o.rank = s.rank - 1, o.d[0] = s.d[0];
    for (int k = 2; k < s.rank; k++) o.d[k - 1] = s.d[k];
    return v.reshape(o);
}

struct Bins {
    int K;
    float R;
    Tensor values(Graph& g) const { return symexp(-R + iota(g, K) * (2.0 * R / (K - 1))); }
};

inline Tensor decode(Tensor logits, const Bins& b) { return sum(softmax(logits) * b.values(logits.graph())); }

inline Tensor hl_gauss(Tensor y, const Bins& b, double sigma_ratio) {
    double w = 2.0 * b.R / (b.K - 1), inv = 1.0 / (std::sqrt(2.0) * sigma_ratio * w);
    Tensor cdf = erf((-b.R + (iota(y.graph(), b.K + 1) - 0.5) * w - y) * inv);
    Tensor Z = slice(cdf, -1, b.K, b.K + 1) - slice(cdf, -1, 0, 1);
    return detach((slice(cdf, -1, 1, b.K + 1) - slice(cdf, -1, 0, b.K)) / Z);
}

}  // namespace ad
