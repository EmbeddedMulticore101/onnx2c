/* This file is part of onnx2c.
 * QLinearConv with ONNX requantization. No graph parameters are rewritten.
 */
#include "spatialfilter.h"

namespace toC {
class QLinearConv : public SpatialFilter {
public:
    QLinearConv() { op_name = "QLinearConv"; }
    const Tensor* get_X() const override { return get_input_tensor(0); }
    Tensor* get_W() const override { return get_input_tensor(3); }
    bool has_bias() const {
        return get_number_of_inputs() >= 9 && get_input_tensor(8)->is_used();
    }
    void print_output_cell_init(std::ostream& dst, const std::string& y_idx) const override {
        INDT_3 << "int32_t a = " << (has_bias() ? "bias[m]" : "0") << ";\n";
    }
    void print_output_cell_calc(std::ostream& dst, const std::string& x_idx,
                               const std::string& w_idx, const std::string& y_idx) const override {
        const char* channel = get_input_tensor(5)->data_num_elem() == 1 ? "0" : "m";
        INDT_4 << "a += ((int32_t)x" << x_idx << " - (int32_t)x_zero_point[0]) * ((int32_t)w"
               << w_idx << " - (int32_t)w_zero_point[" << channel << "]);\n";
    }
    void print_requantization(std::ostream& dst, const std::string& acc,
                              const std::string& index, const std::string& channel) const {
        const Tensor* y = get_output_tensor(0);
        const auto [lower, upper] = y->get_type_bounds();
        const std::string weight_channel = get_input_tensor(4)->data_num_elem() == 1 ? "0" : channel;
        INDT_3 << "float scale = (x_scale[0] * w_scale[" << weight_channel << "]) / y_scale[0];\n";
        INDT_3 << "float value = nearbyintf((float)" << acc << " * scale) + (float)y_zero_point[0];\n";
        INDT_3 << "y" << index << " = (" << y->data_type_str() << ")MIN(MAX(value, "
               << lower << "), " << upper << ");\n";
    }
    void print_output_cell_finalize(std::ostream& dst, const std::string& y_idx) const override {
        print_requantization(dst, "a", y_idx, "m");
    }
    void print(std::ostream& dst) const override {
        print_header_info_comment(dst);
        const Tensor* x = get_X();
        const Tensor* w = get_W();
        const bool external = options.quant &&
            x->data_type == onnx::TensorProto_DataType_UINT8 &&
            w->data_type == onnx::TensorProto_DataType_INT8 &&
            get_input_tensor(4)->data_num_elem() == 1 && get_input_tensor(5)->data_num_elem() == 1 &&
            (get_numDataDim() == 1 || get_numDataDim() == 2);
        if (external) {
            const int count = get_output_tensor(0)->data_num_elem();
            const int in_batch = x->data_num_elem() / x->data_dim[0];
            const int out_batch = count / x->data_dim[0];
            const int spatial = w->data_num_elem() / w->data_dim[0] / w->data_dim[1];
            dst << "#ifdef ONNX2C_EXTERNAL_KERNELS\n";
            INDT_1 << "int32_t accum[" << count << "];\n";
            INDT_1 << "int8_t packed_weights[" << w->data_num_elem() << "];\n";
            INDT_1 << "for (unsigned m = 0; m < " << w->data_dim[0] << "; ++m)\n";
            INDT_1 << "for (unsigned c = 0; c < " << w->data_dim[1] << "; ++c)\n";
            INDT_1 << "for (unsigned k = 0; k < " << spatial << "; ++k)\n";
            INDT_2 << "packed_weights[(m * " << spatial << " + k) * " << w->data_dim[1]
                   << " + c] = ((const int8_t*)w)[(m * " << w->data_dim[1] << " + c) * " << spatial << " + k];\n";
            INDT_1 << "for (unsigned b = 0; b < " << x->data_dim[0] << "; ++b) {\n";
            INDT_2 << (get_numDataDim() == 1 ? "QConv1d" : "QConv2d")
                   << "(accum + b * " << out_batch << ", (uint8_t*)x + b * " << in_batch
                   << ", packed_weights, " << (has_bias() ? "(int32_t*)bias" : "(int32_t*)0")
                   << ", x_zero_point, w_zero_point, ";
            if (get_numDataDim() == 2) dst << x->data_dim[2] << ", ";
            dst << x->data_dim.back() << ", " << x->data_dim[1] << ", " << w->data_dim[0] << ", ";
            for (auto v : kernel_shape) dst << v << ", ";
            for (auto v : strides) dst << v << ", ";
            for (auto v : dilations) dst << v << ", ";
            for (auto v : pads) dst << v << ", ";
            dst << group << ");\n";
            INDT_1 << "}\n";
            const auto [lower, upper] = get_output_tensor(0)->get_type_bounds();
            INDT_1 << "for (unsigned i = 0; i < " << count << "; ++i) {\n";
            INDT_2 << "float scale = (x_scale[0] * w_scale[0]) / y_scale[0];\n";
            INDT_2 << "float value = nearbyintf((float)accum[i] * scale) + (float)y_zero_point[0];\n";
            INDT_2 << "((" << get_output_tensor(0)->data_type_str() << "*)y)[i] = ("
                   << get_output_tensor(0)->data_type_str() << ")MIN(MAX(value, " << lower << "), " << upper << ");\n";
            INDT_1 << "}\n";
            dst << "#else\n";
        }
        print_loop_with_padding_checks(dst);
        if (external) dst << "#endif\n";
    }
    void resolve() override {
        name_input(0, "x"); name_input(1, "x_scale"); name_input(2, "x_zero_point");
        name_input(3, "w"); name_input(4, "w_scale"); name_input(5, "w_zero_point");
        name_input(6, "y_scale"); name_input(7, "y_zero_point");
        if (has_bias()) name_input(8, "bias");
        for (unsigned i : {1u, 2u, 6u, 7u})
            if (get_input_tensor(i)->data_num_elem() != 1) ERROR("QLinearConv activation parameters must be scalar");
        for (unsigned i : {4u, 5u})
            if (get_input_tensor(i)->data_num_elem() != 1 &&
                get_input_tensor(i)->data_num_elem() != get_W()->data_dim[0])
                ERROR("QLinearConv weight parameters must be scalar or per output channel");
        resolve_strides(); resolve_dilations(); resolve_pads(); resolve_kernel_shape();
        Tensor* y = new Tensor;
        y->data_dim = resolve_output_size();
        y->data_type = get_input_tensor(7)->data_type;
        register_output(y, "y");
    }
};
} // namespace toC
