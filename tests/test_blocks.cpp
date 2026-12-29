#include "../src/func/matmul.cpp"
#include "../src/func/bias.cpp"
#include "../src/func/norm.cpp"
#include "../src/func/softmax.cpp"
#include "../src/func/activation.cpp"
#include <cmath>
#include <cstdio>

static int failures = 0;

static void check(const char* name, bool ok) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) failures++;
}

static bool near(float a, float b) { return std::fabs(a - b) < 1e-3f; }

int main() {
    {   // matmul: [2,3] x [3,2]
        float A[] = {1, 2, 3, 4, 5, 6}, B[] = {7, 8, 9, 10, 11, 12}, C[4];
        matmul<float>(2, 3, 2, A, B, C);
        check("matmul", C[0] == 58 && C[1] == 64 && C[2] == 139 && C[3] == 154);
    }
    {   // bias_add
        float C[] = {1, 1, 2, 2}, b[] = {0, -1};
        bias_add<float>(2, 2, b, C);
        check("bias_add", C[0] == 1 && C[1] == 0 && C[2] == 2 && C[3] == 1);
    }
    {   // rmsnorm
        float X[] = {3, 4, 0, 0}, g[] = {1, 1}, o[4];
        rmsnorm<float>(2, 2, X, g, o);
        check("rmsnorm", near(o[0], 0.849f) && near(o[1], 1.131f) && o[2] == 0 && o[3] == 0);
    }
    {   // relu: scalar, separate output, in place
        float in[] = {-1, 0, 2, -3}, out[4], ip[] = {-1, 0, 2, -3};
        relu<float>(4, in, out);
        check("relu (separate output)", out[0] == 0 && out[1] == 0 && out[2] == 2 && out[3] == 0);
        relu<float>(4, ip);
        check("relu (in place)", ip[0] == 0 && ip[1] == 0 && ip[2] == 2 && ip[3] == 0);
        check("relu (scalar)", relu(-2.0f) == 0 && relu(3.0f) == 3);
    }
    {   // sigmoid: 0.5 at 0, symmetric, saturates without NaN
        check("sigmoid values", near(sigmoid(0.0f), 0.5f) && near(sigmoid(2.0f), 0.8808f) && near(sigmoid(-2.0f), 0.1192f));
        check("sigmoid symmetry", near(sigmoid(2.0f) + sigmoid(-2.0f), 1.0f));
        check("sigmoid saturation", sigmoid(100.0f) == 1.0f && sigmoid(-1000.0f) == 0.0f);
        float in[] = {0, 2, -2}, out[3];
        sigmoid<float>(3, in, out);
        check("sigmoid (array)", near(out[0], 0.5f) && near(out[1], 0.8808f) && near(out[2], 0.1192f));
    }
    {   // silu = x * sigmoid(x)
        check("silu values", silu(0.0f) == 0 && near(silu(2.0f), 1.7616f) && near(silu(-2.0f), -0.2384f));
        check("silu large input ~ identity", near(silu(10.0f), 10.0f));
        float in[] = {0, 2, -2}, out[3];
        silu<float>(3, in, out);
        check("silu (array)", out[0] == 0 && near(out[1], 1.7616f) && near(out[2], -0.2384f));
        silu<float>(3, in);
        check("silu (in place)", in[0] == 0 && near(in[1], 1.7616f) && near(in[2], -0.2384f));
    }
    {   // softmax: [2,1,0.1] -> 0.659 0.242 0.099; huge logits must not NaN
        float X[] = {2, 1, 0.1f, 1000, 1001, 1002}, o[6];
        softmax<float>(2, 3, X, o);
        check("softmax values", near(o[0], 0.659f) && near(o[1], 0.242f) && near(o[2], 0.099f));
        check("softmax no overflow", near(o[3], 0.090f) && near(o[4], 0.245f) && near(o[5], 0.665f));
        check("softmax rows sum to 1", near(o[0] + o[1] + o[2], 1.0f) && near(o[3] + o[4] + o[5], 1.0f));
        softmax<float>(2, 3, X, X);
        check("softmax (in place)", near(X[0], 0.659f) && near(X[5], 0.665f));
    }
    {   // XOR MLP: y = relu(x W1 + b1) W2
        float x[] = {0, 0, 0, 1, 1, 0, 1, 1};
        float W1[] = {1, 1, 1, 1}, b1[] = {0, -1}, W2[] = {1, -2};
        float h[8], y[4];
        matmul<float>(4, 2, 2, x, W1, h);
        bias_add<float>(4, 2, b1, h);
        relu<float>(8, h);
        matmul<float>(4, 2, 1, h, W2, y);
        check("XOR MLP", y[0] == 0 && y[1] == 1 && y[2] == 1 && y[3] == 0);
    }
    return failures;
}
