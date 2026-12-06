// api.h — graph tracing, modules, and host evaluation API.
#pragma once

#include <stdint.h>

#include <deque>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ad {

namespace detail {
struct GraphImpl;
struct HostRunImpl;
struct ProgramImpl;
struct Access;
}  // namespace detail

enum class DType : uint8_t { F32, Act, I32, U8 };

struct Error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

constexpr int kMaxRank = 4;
struct Shape {
    int rank = 1;
    int d[kMaxRank] = {1, 1, 1, 1};
    Shape() = default;
    Shape(std::initializer_list<int> dims) {
        if (dims.size() < 1 || dims.size() > (size_t)kMaxRank) throw Error("a shape has rank 1..4");
        rank = (int)dims.size();
        int k = 0;
        for (int v : dims) {
            if (v < 1) throw Error("shape dimensions must be >= 1");
            d[k++] = v;
        }
    }
    int operator[](int axis) const { return d[axis < 0 ? axis + rank : axis]; }
    long numel() const {
        long n = 1;
        for (int k = 0; k < rank; k++) n *= d[k];
        return n;
    }
};

struct Site {
    const char* file;
    int line;
    Site(const char* f = __builtin_FILE(), int l = __builtin_LINE()) : file(f), line(l) {}
};
#define AD_SITE ::ad::Site()

class Graph;

class Tensor {
  public:
    Shape shape() const;
    DType dtype() const;
    Graph& graph() const;
    Tensor reshape(Shape, Site s = AD_SITE) const;

    Graph* g_ = nullptr;
    uint32_t id_ = 0;
};

struct Arg {
    Tensor t;
    double c = 0.0;
    Site site;
    Arg(Tensor t, Site s = AD_SITE) : t(t), site(s) {}
    Arg(double c, Site s = AD_SITE) : c(c), site(s) {}
};

// Elementwise. Shapes broadcast as in numpy: aligned at the last axis.
Tensor operator+(Tensor, Arg);  Tensor operator+(double, Arg);
Tensor operator-(Tensor, Arg);  Tensor operator-(double, Arg);
Tensor operator*(Tensor, Arg);  Tensor operator*(double, Arg);
Tensor operator/(Tensor, Arg);  Tensor operator/(double, Arg);
Tensor operator-(Arg);
Tensor exp(Tensor, Site s = AD_SITE);    Tensor log(Tensor, Site s = AD_SITE);
Tensor log1p(Tensor, Site s = AD_SITE);  Tensor expm1(Tensor, Site s = AD_SITE);
Tensor tanh(Tensor, Site s = AD_SITE);   Tensor sigmoid(Tensor, Site s = AD_SITE);
Tensor silu(Tensor, Site s = AD_SITE);   Tensor erf(Tensor, Site s = AD_SITE);
Tensor abs(Tensor, Site s = AD_SITE);    Tensor sqrt(Tensor, Site s = AD_SITE);
Tensor rsqrt(Tensor, Site s = AD_SITE);  Tensor sq(Tensor, Site s = AD_SITE);
Tensor sign(Tensor, Site s = AD_SITE);
Tensor min(Tensor, Arg);
Tensor max(Tensor, Arg);
Tensor clamp(Tensor, double lo, double hi, Site s = AD_SITE);

Tensor operator<(Tensor, Arg);   Tensor operator<(double, Arg);
Tensor operator<=(Tensor, Arg);  Tensor operator<=(double, Arg);
Tensor operator>(Tensor, Arg);   Tensor operator>(double, Arg);
Tensor operator>=(Tensor, Arg);  Tensor operator>=(double, Arg);
Tensor operator==(Tensor, Arg);  Tensor operator!=(Tensor, Arg);
Tensor operator&(Tensor, Arg);   Tensor operator|(Tensor, Arg);
Tensor operator!(Arg);
Tensor where(Tensor cond, Arg a, Arg b);
Tensor detach(Tensor, Site s = AD_SITE);

Tensor sum(Tensor, int axis = -1, Site s = AD_SITE);
Tensor mean(Tensor, int axis = -1, Site s = AD_SITE);
Tensor amax(Tensor, int axis = -1, Site s = AD_SITE);
Tensor masked_sum(Tensor x, Tensor mask, int axis = -1, Site s = AD_SITE);
Tensor masked_max(Tensor x, Tensor mask, int axis = -1, Site s = AD_SITE);
Tensor sum_rows(Tensor, Site s = AD_SITE);
Tensor mean_rows(Tensor, Site s = AD_SITE);

Tensor permute(Tensor, std::vector<int> perm, Site s = AD_SITE);
Tensor slice(Tensor, int axis, int lo, int hi, Site s = AD_SITE);
Tensor concat(Tensor a, Tensor b, int axis = -1, Site s = AD_SITE);
Tensor gather(Tensor x, int axis, Tensor idx, Site s = AD_SITE);
Tensor onehot(Tensor idx, int n, Site s = AD_SITE);
Tensor iota(Graph&, int n, int axis = 0, int rank = 1, Site s = AD_SITE);
Tensor embed(Tensor table, Tensor ids, Site s = AD_SITE);
Tensor bmm(Tensor a, Tensor b, bool ta = false, bool tb = false, Site s = AD_SITE);

Tensor table_lookup_monotone(Tensor table, Tensor x, double lo, double hi, Site s = AD_SITE);
Tensor normal(Tensor key, const char* tag, Shape, Site s = AD_SITE);

struct TensorSpec {
    Shape shape;
    DType dt = DType::F32;
};
struct HostTensor {
    Shape shape;
    std::vector<double> v;
};
struct LaunchCtx {
    const void* const* in;   // device pointers matching ExternOp inputs
    void* const* out;        // device pointers matching ExternOp outputs (nullptr for dead outputs)
    void* scratch;           // 256-byte aligned arena scratch buffer (nullptr if scratch_bytes == 0)
    void* stream;            // gpuStream_t
    void* lane;              // GemmLane*
};
struct ExternOp {
    std::string name;
    std::vector<TensorSpec> outputs;
    std::function<void(const std::vector<HostTensor>& in, std::vector<HostTensor>& out)> host;
    std::string device;
    int grid = 0;
    std::function<std::vector<Tensor>(const std::vector<Tensor>& in, const std::vector<Tensor>& out,
                                      const std::vector<Tensor>& dout)>
        vjp;
    uint32_t act_mask = 0;                  // bit j: pass input j as act_t (ParamA for parameters)
    std::map<std::string, int64_t> consts;  // emitted as constexpr long constants in the op's namespace
    Site site{nullptr, 0};                  // optional #line origin for device code diagnostics
    long scratch_bytes = 0;                 // optional temporary arena scratch for launch
    std::function<void(const LaunchCtx&)> launch;  // optional precompiled GPU launcher (skips RTC)
};
std::vector<Tensor> extern_op(const ExternOp&, const std::vector<Tensor>& inputs, Site s = AD_SITE);

// ------------------------------------------------------- parameters
enum class Role : uint8_t { Matrix, InputMatrix, OutputMatrix, Vector, Scalar };
inline bool is_matrix(Role r) { return r == Role::Matrix || r == Role::InputMatrix || r == Role::OutputMatrix; }
enum class LrMult : uint8_t { One, Output };

struct Rng {
    uint64_t s;
    uint64_t next();
    float uniform();
    float normal();
};
struct Init {
    enum Kind { UniformFanIn, Kaiming, Normal, Zeros, Ones, Constant, Custom } kind = UniformFanIn;
    float a = 0.0f;
    std::function<void(float*, long, Rng&)> fn;
};

struct ParamSpec {
    std::string path;
    int rows, cols;
    Role role;
    LrMult lr;
    Init init;
    long offset;
    int splits = 1;
};

struct Group;
struct Registry;

struct Param {
    Group* group = nullptr;
    int id = -1;
    int rows = 0, cols = 0;
};

struct State {
    int id;
    int width;
    std::string path;
};

class Module {
  public:
    Module(Registry&, Group&, const std::string& name);
    Module(Module* parent, const std::string& name, Group* group = nullptr);
    virtual ~Module() = default;
    Module(const Module&) = delete;
    Module& operator=(const Module&) = delete;
    Param param(const std::string& name, int rows, int cols, Role, Init, LrMult = LrMult::One, int splits = 1);
    State& state(const std::string& name, int width);
    Group& group() const { return *group_; }
    const std::string& path() const { return path_; }

  private:
    Registry* reg_;
    Group* group_;
    std::string path_;
    std::deque<State> states_;
};

Tensor use(Graph&, const Param&, Site s = AD_SITE);

struct Linear : Module {
    Param W, b;
    int in_dim = 0, out_dim = 0;
    Linear(Module* parent, const std::string& name, int in, int out, Role role = Role::Matrix,
           Init init = {}, LrMult lr = LrMult::One, Init bias = {Init::Zeros}, int splits = 1, int align = 8);
    Tensor operator()(Tensor x, DType out = DType::F32, Site s = AD_SITE) const;
};

struct Mlp : Module {
    std::vector<std::unique_ptr<Linear>> lin;
    std::vector<Param> gain, shift;
    Mlp(Module* parent, const std::string& name, std::vector<int> dims, Role out_role = Role::OutputMatrix,
        LrMult out_lr = LrMult::One, Init out_bias = {Init::Zeros});
    Tensor operator()(Tensor x, Site s = AD_SITE) const;
};

struct Registry {
    Registry();
    ~Registry();
    Group& group(const char* name);
    void finalize(uint64_t seed);
    float* host(const Param&);
    const std::vector<float>& host_weights(const Group&) const;
    const std::vector<ParamSpec>& specs(const Group&) const;
    std::vector<Param> params() const;
    std::string path(const Param&) const;
    const ParamSpec& spec(const Param&) const;

  private:
    friend struct detail::Access;
    std::vector<std::unique_ptr<Group>> groups_;
    int states_ = 0;
};

// --------------------------------------------------------- sequences
Tensor scan(Tensor a, Tensor b, State&, Site s = AD_SITE);

// ---------------------------------------------------------- the graph
class Graph {
  public:
    Graph();
    ~Graph();
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;

    Tensor input(const char* name, Shape, DType, const void* dev = nullptr, Site s = AD_SITE);

    Tensor stat(const char* name, Tensor per_row, Site s = AD_SITE);
    void log(const char* name, Tensor scalar, Site s = AD_SITE);
    void output(const char* name, Tensor, Site s = AD_SITE);
    void store_rows(Tensor dst, Tensor rows, Tensor value, Site s = AD_SITE);

    template <class F>
    auto frozen(F&& fn) -> decltype(fn()) {
        struct Scope {
            Graph* g;
            ~Scope() { g->freeze(-1); }
        } scope{this};
        freeze(+1);
        return fn();
    }

    struct SeqLayout {
        enum Kind { None, Sequences, Step, Slots } kind = None;
        int T = 1, E = 0, N = 0;
        Tensor env, done, trunc;
    };
    void set_seq(const SeqLayout&);
    Tensor input_named(const char* name, Site s = AD_SITE) const;
    Tensor state_input(const State& st, Site s = AD_SITE) const { return input_named(st.path.c_str(), s); }

  private:
    friend struct detail::Access;
    void freeze(int d);
    std::unique_ptr<detail::GraphImpl> impl_;
};

// ------------------------------------------------- host evaluation
enum class Casts : uint8_t { Exact, Mirror };

struct HostFeed {
    std::map<std::string, std::vector<double>> v;
    void set(const std::string& name, std::vector<double> x) { v[name] = std::move(x); }
};

class HostRun {
  public:
    HostRun(Graph&, Tensor loss, const HostFeed&, Casts = Casts::Exact);
    ~HostRun();
    std::vector<double> value(Tensor) const;
    double item(Tensor) const;
    double log(const char* name) const;
    std::vector<double> grad(Tensor input) const;
    std::vector<double> grad(const Param&) const;

  private:
    std::unique_ptr<detail::HostRunImpl> impl_;
};

struct GradCheckOpts {
    int coords = 48;
    double h = 1e-4;
    double tol = 1e-6;
};
struct GradCheckReport {
    double value = 0, max_rel = 0, max_abs = 0, cosine = 0, rel_l2 = 0, tol = 0;
    int coords = 0, kinks = 0;
    std::string worst, kink_list;
    bool ok() const { return coords > 0 && max_rel < tol; }
};
GradCheckReport gradcheck(Graph&, Tensor loss, const HostFeed&, GradCheckOpts = {});
std::string inspect_program(Graph&, Tensor loss, std::vector<Group*> train = {}, std::vector<Tensor> input_grads = {},
                            int cus = 24, int wmma = 0);

}  // namespace ad
