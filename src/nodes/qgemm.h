/* This file is part of onnx2c.
 * QGemm, preserving the quantized ONNX output scale and zero point.
 */
#pragma once
#include "node.h"

namespace toC {
class QGemm : public Node {
public:
    QGemm() { op_name = "QGemm"; }
    float alpha = 1.0f;
    int transA = 0, transB = 0;

    bool has_input(unsigned index) const {
        return get_number_of_inputs() > index && get_input_tensor(index) &&
               get_input_tensor(index)->is_used();
    }

    void parseAttributes(onnx::NodeProto& node) override {
        for (const auto& a : node.attribute()) {
            if (a.name() == "alpha") alpha = parse_attribute_float(a);
            else if (a.name() == "transA") transA = parse_attribute_int(a);
            else if (a.name() == "transB") transB = parse_attribute_int(a);
            else ERROR("unknown QGemm attribute: " << a.name());
        }
    }

    void resolve() override {
        name_input(0, "A"); name_input(1, "a_scale"); name_input(2, "a_zero_point");
        name_input(3, "B"); name_input(4, "b_scale");
        if (has_input(5)) name_input(5, "b_zero_point");
        if (has_input(6)) name_input(6, "C");
        if (has_input(7)) name_input(7, "y_scale");
        if (has_input(8)) name_input(8, "y_zero_point");
        const Tensor* a = get_input_tensor(0);
        const Tensor* b = get_input_tensor(3);
        if (a->rank() != 2 || b->rank() != 2) ERROR("QGemm matrices must have rank 2");
        const int m = a->data_dim[transA ? 1 : 0];
        const int k = a->data_dim[transA ? 0 : 1];
        const int n = b->data_dim[transB ? 0 : 1];
        if (k != b->data_dim[transB ? 1 : 0]) ERROR("QGemm reduction dimension mismatch");
        if (has_input(6)) {
            const Tensor* c = get_input_tensor(6);
            if (c->rank() > 2 || (c->rank() == 1 && c->data_dim[0] != 1 && c->data_dim[0] != n) ||
                (c->rank() == 2 && ((c->data_dim[0] != 1 && c->data_dim[0] != m) ||
                                       (c->data_dim[1] != 1 && c->data_dim[1] != n))))
                ERROR("QGemm bias is not broadcastable to the output");
        }
        Tensor* y = new Tensor;
        y->data_dim = {m, n};
        y->data_type = has_input(7) ? (has_input(8) ? get_input_tensor(8)->data_type :
                                      onnx::TensorProto_DataType_UINT8) : onnx::TensorProto_DataType_FLOAT;
        register_output(y, "Y");
    }

    void print(std::ostream& dst) const override {
        const Tensor* a = get_input_tensor(0);
        const Tensor* b = get_input_tensor(3);
        const Tensor* y = get_output_tensor(0);
        const int m = y->data_dim[0], n = y->data_dim[1];
        const int k = a->data_dim[transA ? 0 : 1];
        const bool external = options.quant && !transA && transB &&
            a->data_type == onnx::TensorProto_DataType_UINT8 &&
            b->data_type == onnx::TensorProto_DataType_INT8 && has_input(5) &&
            get_input_tensor(4)->data_num_elem() == 1 && get_input_tensor(5)->data_num_elem() == 1 &&
            (!has_input(6) || (get_input_tensor(6)->rank() == 1 && get_input_tensor(6)->data_dim[0] == n));
        INDT_1 << "/* QGemm: accumulate, round to nearest even, then saturate. */\n";
        if (external) {
            dst << "#ifdef ONNX2C_EXTERNAL_KERNELS\n";
            INDT_1 << "int32_t accum[" << m << "][" << n << "];\n";
            INDT_1 << "QGemm((int32_t*)accum, (uint8_t*)A, (int8_t*)B, "
                   << (has_input(6) ? "(int32_t*)C" : "(int32_t*)0")
                   << ", (uint8_t*)a_zero_point, (int8_t*)b_zero_point, " << m << ", " << k << ", " << n << ");\n";
            dst << "#endif\n";
        }
        INDT_1 << "for (unsigned r = 0; r < " << m << "; ++r)\n";
        INDT_1 << "for (unsigned c = 0; c < " << n << "; ++c) {\n";
        if (external) {
            dst << "#ifdef ONNX2C_EXTERNAL_KERNELS\n";
            INDT_2 << "int32_t acc = accum[r][c];\n";
            dst << "#else\n";
        }
        INDT_2 << "int32_t acc = 0;\n";
        INDT_2 << "for (unsigned i = 0; i < " << k << "; ++i) {\n";
        const std::string b_zp = !has_input(5) ? "0" :
            (get_input_tensor(5)->data_num_elem() == 1 ? "b_zero_point[0]" : "b_zero_point[c]");
        INDT_3 << "acc += ((int32_t)" << (transA ? "A[i][r]" : "A[r][i]")
               << " - (int32_t)a_zero_point[0]) * ((int32_t)"
               << (transB ? "B[c][i]" : "B[i][c]") << " - (int32_t)" << b_zp << ");\n";
        INDT_2 << "}\n";
        if (has_input(6)) {
            const Tensor* c = get_input_tensor(6);
            std::string index;
            if (c->rank() == 0) index = "[0]";
            else if (c->rank() == 1) index = c->data_dim[0] == 1 ? "[0]" : "[c]";
            else index = std::string(c->data_dim[0] == 1 ? "[0]" : "[r]") +
                         (c->data_dim[1] == 1 ? "[0]" : "[c]");
            INDT_2 << "acc += C" << index << ";\n";
        }
        if (external) dst << "#endif\n";
        INDT_2 << "float scale = " << alpha << " * a_scale[0] * b_scale["
               << (get_input_tensor(4)->data_num_elem() == 1 ? "0" : "c") << "]";
        if (has_input(7)) dst << " / y_scale[0]";
        dst << ";\n";
        if (has_input(7)) {
            const auto [lower, upper] = y->get_type_bounds();
            INDT_2 << "float value = nearbyintf((float)acc * scale) + "
                   << (has_input(8) ? "(float)y_zero_point[0]" : "0.0f") << ";\n";
            INDT_2 << "Y[r][c] = (" << y->data_type_str() << ")MIN(MAX(value, "
                   << lower << "), " << upper << ");\n";
        } else INDT_2 << "Y[r][c] = (float)acc * scale;\n";
        INDT_1 << "}\n";
    }
};
} // namespace toC
