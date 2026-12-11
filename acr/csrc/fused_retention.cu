#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <climits>
#include <cfloat>
#include <type_traits>

constexpr unsigned ALL = 0xffffffffu;

// One warp owns one example. Each lane holds at most two complete candidates.
template<class T> __device__ T broadcast(T value, int lane) {
    return __shfl_sync(ALL, value, lane);
}

template<class T> __device__ void warp_argmin(T& value, int& key) {
    #pragma unroll
    for (int delta = 16; delta; delta /= 2) {
        T other = __shfl_down_sync(ALL, value, delta);
        int other_key = __shfl_down_sync(ALL, key, delta);
        if (other < value || (other == value && other_key < key)) {
            value = other;
            key = other_key;
        }
    }
    value = broadcast(value, 0);
    key = broadcast(key, 0);
}

template<int M, class A> __device__ A slot_mean(const A (&values)[M]) {
    // Match NumPy's short axis summation, including the eight-slot pairwise tree.
    if constexpr (M == 8) {
        return (((values[0]+values[1])+(values[2]+values[3]))+
                ((values[4]+values[5])+(values[6]+values[7]))) / A(8);
    } else {
        A sum = A(0);
        #pragma unroll
        for (int j = 0; j < M; ++j) sum += values[j];
        return sum / A(M);
    }
}

template<int M> __device__ int label(unsigned code, int j) {
    return (code >> (4*(M-1-j))) & 15u;
}

template<class IO, class A, int M, int N>
__device__ bool select_row(int K, int C, const IO (&weights)[N], const unsigned (&codes)[N],
                           const int (&keys)[N], double lambda, A* lm, A* maxima,
                           bool* out_mask, IO* out_lm, IO* out_mass, IO* out_obj,
                           long long* out_size) {
    const int lane = threadIdx.x;
    const A lam = A(lambda);
    for (int t = lane; t < M*C; t += 32) lm[t] = 0;
    if (lane < M) maxima[lane] = 0;
    bool taken[N] = {};
    A mass = 0, current = lam;
    int count = 0;
    int key = INT_MAX;
    #pragma unroll
    for (int g = 0; g < N; ++g) key = min(key, keys[g]);
    A dummy = 0;
    warp_argmin(dummy, key);
    __syncwarp();
    while (key != INT_MAX) {
        int winner = key & 63;
        int group = winner >> 5;
        unsigned local_code = codes[0];
        A local_weight = A(weights[0]);
        if constexpr (N == 2) {
            if (group) {
                local_code = codes[1];
                local_weight = A(weights[1]);
            }
        }
        unsigned code = broadcast(local_code, winner & 31);
        A add = broadcast(local_weight, winner & 31);
        #pragma unroll
        for (int g = 0; g < N; ++g)
            if (group == g && lane == (winner & 31)) taken[g] = true;
        ++count;
        mass += add;
        if (lane < M) {
            int dest = lane*C + label<M>(code, lane);
            A updated = lm[dest] + add;
            lm[dest] = updated;
            maxima[lane] = max(maxima[lane], updated);
        }
        __syncwarp();
        if (count == 1) {
            A values[M];
            #pragma unroll
            for (int j = 0; j < M; ++j) values[j] = maxima[j];
            current = (mass > 0 ? A(1) - slot_mean(values) / mass : A(0)) + lam*(A(1)-mass);
        }
        if (count == K) break;
        A objectives[N], best = A(INFINITY);
        key = INT_MAX;
        #pragma unroll
        for (int g = 0; g < N; ++g) {
            A obj = A(INFINITY);
            if (!taken[g] && keys[g] != INT_MAX) {
                A v[M], w = A(weights[g]), total = mass + w;
                #pragma unroll
                for (int j = 0; j < M; ++j)
                    v[j] = max(maxima[j], lm[j*C + label<M>(codes[g],j)] + w);
                obj = (total > 0 ? A(1) - slot_mean(v) / total : A(0)) + lam*(A(1)-total);
                if (obj < best || (obj == best && keys[g] < key)) {
                    best = obj;
                    key = keys[g];
                }
            }
            objectives[g] = obj;
        }
        warp_argmin(best, key);
        if (key == INT_MAX) break;
        if constexpr (std::is_same<A,float>::value) {
            // For nonnegative posterior weights with mass <= 1, this exceeds the
            // rounding error of the <=64 additions, row mean and mass division.
            // Replay close decisions in binary64, using the same on-chip storage.
            A tol = 512.0f * FLT_EPSILON * (1.0f + fabsf(lam));
            bool close = fabsf(best-current) <= 2*tol;
            if (best < current) {
                #pragma unroll
                for (int g = 0; g < N; ++g)
                    close |= keys[g] != key && objectives[g]-best <= 2*tol;
            }
            if (__any_sync(ALL, close)) return false;
        }
        if (!(best < current)) break;
        current = best;
        __syncwarp();  // finish reading the previous state before updating it
    }
    __syncwarp();
    #pragma unroll
    for (int g = 0; g < N; ++g)
        if (out_mask && lane + 32*g < K) out_mask[lane + 32*g] = taken[g];
    for (int t = lane; t < M*C; t += 32) out_lm[t] = IO(lm[t]);
    if (lane == 0) {
        *out_mass = IO(mass);
        *out_size = count;
        if (out_obj) *out_obj = IO(current);
    }
    return true;
}

template<class IO, int M, int N>
__global__ void fused_greedy_acr(const int64_t* labels, const IO* w, const bool* mask, int K, int C,
                       double lambda, bool ranked, bool* sel, IO* masses, IO* mass, IO* obj,
                       long long* size, bool* refined) {
    __shared__ double state[M*16 + M];
    int lane = threadIdx.x, b = blockIdx.x;
    IO weights[N];
    unsigned codes[N];
    bool valid[N];
    int keys[N];
    #pragma unroll
    for (int g = 0; g < N; ++g) {
        int k = 32*g + lane;
        valid[g] = k < K && mask[b*K+k];
        weights[g] = valid[g] ? w[b*K+k] : IO(0);
        unsigned code = 0;
        #pragma unroll
        for (int j = 0; j < M; ++j)
            if (valid[g]) code = (code << 4) | unsigned(labels[(b*K+k)*M+j]);
        codes[g] = code;
        keys[g] = valid[g] ? k*64+k : INT_MAX;
    }
    if (!ranked) {
        int ranks[N] = {};
        #pragma unroll
        for (int h = 0; h < N; ++h) {
            for (int t = 0; t < 32; ++t) {
                IO ow = broadcast(weights[h], t);
                unsigned oc = broadcast(codes[h], t);
                bool ok = broadcast(int(valid[h]), t);
                #pragma unroll
                for (int g = 0; g < N; ++g)
                    ranks[g] += ok && (ow > weights[g] || (ow == weights[g] &&
                        (oc < codes[g] || (oc == codes[g] && h*32+t < g*32+lane))));
            }
        }
        #pragma unroll
        for (int g = 0; g < N; ++g)
            if (valid[g]) keys[g] = 64*ranks[g]+32*g+lane;
    }
    bool fallback = false;
    if constexpr (std::is_same<IO,float>::value) {
        auto shared = reinterpret_cast<float*>(state);
        bool done = select_row<IO,float,M,N>(K,C,weights,codes,keys,lambda,shared,shared+M*16,
            sel ? sel+b*K : nullptr,masses+b*M*C,mass+b,obj ? obj+b : nullptr,size+b);
        fallback = !done;
        if (done) {
            if (refined && lane == 0) refined[b] = false;
            return;
        }
        __syncwarp();
    }
    select_row<IO,double,M,N>(K,C,weights,codes,keys,lambda,state,state+M*16,
        sel ? sel+b*K : nullptr,masses+b*M*C,mass+b,obj ? obj+b : nullptr,size+b);
    if (refined && lane == 0) refined[b] = fallback;
}

template<class T, int M> void launch_dim(int B, int K, int C, double lam, bool ranked,
    const int64_t* labels, const T* weights, const bool* valid, bool* sel, T* lm,
    T* mass, T* obj, long long* size, bool* refined, cudaStream_t stream) {
    if (K <= 32)
        fused_greedy_acr<T,M,1><<<B,32,0,stream>>>(labels,weights,valid,K,C,lam,ranked,sel,lm,mass,obj,size,refined);
    else
        fused_greedy_acr<T,M,2><<<B,32,0,stream>>>(labels,weights,valid,K,C,lam,ranked,sel,lm,mass,obj,size,refined);
}

template<class T> int dispatch(int B, int K, int M, int C, double lam, bool ranked,
    const int64_t* labels, const void* weights, const bool* valid, bool* sel, void* lm,
    void* mass, void* obj, long long* size, bool* refined, cudaStream_t stream) {
    #define RUN(SLOTS) case SLOTS: launch_dim<T,SLOTS>(B,K,C,lam,ranked,labels,(const T*)weights,valid,sel,(T*)lm,(T*)mass,(T*)obj,size,refined,stream); break
    switch (M) { RUN(2); RUN(3); RUN(4); RUN(6); RUN(8); default: return int(cudaErrorInvalidValue); }
    #undef RUN
    return int(cudaGetLastError());
}
extern "C" int acr_launch(int bits, int B, int K, int M, int C, double lam, int ranked,
    const int64_t* labels, const void* weights, const bool* valid, bool* sel, void* lm,
    void* mass, void* obj, long long* size, bool* refined, cudaStream_t stream) {
    if (!B) return 0;
    if (bits == 64)
        return dispatch<double>(B,K,M,C,lam,ranked,labels,weights,valid,sel,lm,mass,obj,size,refined,stream);
    return dispatch<float>(B,K,M,C,lam,ranked,labels,weights,valid,sel,lm,mass,obj,size,refined,stream);
}


// Both selectors consume the same ranked pool and write the same three training outputs.
// A warp owns the entire row. Padding never contributes a label, a vote or a weight.
template<class T, int M, int N>
__global__ void fused_a3bl_marginalize(const int64_t* labels, const T* weights,
        const bool* valid, int K, int C, T* masses, T* retained, long long* size) {
    __shared__ T bins[M * 16];
    const int lane = threadIdx.x;
    const int b = blockIdx.x;
    for (int t = lane; t < M*C; t += 32) bins[t] = T(0);
    __syncwarp();

    T total = 0;
    int count = 0;
    #pragma unroll
    for (int g = 0; g < N; ++g) {
        int k = g*32 + lane;
        int row = b*K + k;
        bool use = k < K && valid[row];
        count += __popc(__ballot_sync(ALL, use));
        if (use) {
            T w = weights[row];
            total += w;
            #pragma unroll
            for (int j = 0; j < M; ++j)
                atomicAdd(&bins[j*C + labels[row*M+j]], w);
        }
    }
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1)
        total += __shfl_down_sync(ALL, total, delta);
    __syncwarp();
    for (int t = lane; t < M*C; t += 32) masses[b*M*C+t] = bins[t];
    if (lane == 0) {
        retained[b] = total;
        size[b] = count;
    }
}

template<class T, int M>
void marginal_dim(int B, int K, int C, const int64_t* labels, const T* w,
        const bool* valid, T* lm, T* mass, long long* size, cudaStream_t stream) {
    if (K <= 32)
        fused_a3bl_marginalize<T,M,1><<<B,32,0,stream>>>(labels,w,valid,K,C,lm,mass,size);
    else
        fused_a3bl_marginalize<T,M,2><<<B,32,0,stream>>>(labels,w,valid,K,C,lm,mass,size);
}

template<class T>
int marginal_dispatch(int B, int K, int M, int C, const int64_t* labels,
        const void* w, const bool* valid, void* lm, void* mass,
        long long* size, cudaStream_t stream) {
    #define MARG(S) case S: marginal_dim<T,S>(B,K,C,labels,(const T*)w,valid,(T*)lm,(T*)mass,size,stream); break
    switch (M) {
        MARG(2); MARG(3); MARG(4); MARG(6); MARG(8);
        default: return int(cudaErrorInvalidValue);
    }
    #undef MARG
    return int(cudaGetLastError());
}

extern "C" int a3bl_launch(int bits, int B, int K, int M, int C, const int64_t* labels,
        const void* w, const bool* valid, void* lm, void* mass,
        long long* size, cudaStream_t stream) {
    if (!B) return 0;
    if (bits == 64) return marginal_dispatch<double>(B,K,M,C,labels,w,valid,lm,mass,size,stream);
    return marginal_dispatch<float>(B,K,M,C,labels,w,valid,lm,mass,size,stream);
}
