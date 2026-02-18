// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

// Flash MLA Decode kernel: uses FlashMLADecode Op from flash_mla_kernel.hpp
//
// NCRISC (Reader): Read Q from sharded memory, pipelined DRAM reads of K chunks
// BRISC (Writer):  Multicast K to S block receivers, tree reduction send/receive
// TRISC (Compute): SDPA flash attention chunking, tree reduction tail

#include "flash_mla_kernel.hpp"

void kernel_main() {
#if defined(COMPILE_FOR_NCRISC)
    uint32_t arg_idx = 0;
    deepseek_b1_ops::FlashMLADecode::ReaderArgs args{
        .q_addr = get_common_arg_val<uint32_t>(0),
        .k_addr = get_common_arg_val<uint32_t>(1),
        .pos_addr = get_common_arg_val<uint32_t>(2),
        .is_output_core = get_arg_val<uint32_t>(arg_idx++),
        .cur_batch = get_arg_val<uint32_t>(arg_idx++),
        .core_num_in_reduce = get_arg_val<uint32_t>(arg_idx++),
        .is_mcast_sender = get_arg_val<uint32_t>(arg_idx++),
        .mcast_start_x = get_arg_val<uint32_t>(arg_idx++),
        .mcast_start_y = get_arg_val<uint32_t>(arg_idx++),
        .mcast_end_x = get_arg_val<uint32_t>(arg_idx++),
        .mcast_end_y = get_arg_val<uint32_t>(arg_idx++),
        .vc = get_arg_val<uint32_t>(arg_idx++),
        .output_core_noc_x = get_arg_val<uint32_t>(arg_idx++),
        .output_core_noc_y = get_arg_val<uint32_t>(arg_idx++),
    };

#elif defined(COMPILE_FOR_BRISC)
    constexpr uint32_t num_tree_reduction_steps = get_named_compile_time_arg_val("num_tree_reduction_steps");
    uint32_t arg_idx = 0;
    uint32_t cur_batch = get_arg_val<uint32_t>(arg_idx++);
    uint32_t core_num_in_reduce = get_arg_val<uint32_t>(arg_idx++);
    uint32_t is_mcast_sender = get_arg_val<uint32_t>(arg_idx++);
    uint32_t mcast_start_x = get_arg_val<uint32_t>(arg_idx++);
    uint32_t mcast_start_y = get_arg_val<uint32_t>(arg_idx++);
    uint32_t mcast_end_x = get_arg_val<uint32_t>(arg_idx++);
    uint32_t mcast_end_y = get_arg_val<uint32_t>(arg_idx++);
    tt_l1_ptr uint32_t* tree_reduction_info = (tt_l1_ptr uint32_t*)(get_arg_addr(arg_idx));
    arg_idx += num_tree_reduction_steps * 4;

    deepseek_b1_ops::FlashMLADecode::WriterArgs args{
        .pos_addr = get_common_arg_val<uint32_t>(0),
        .cur_batch = cur_batch,
        .core_num_in_reduce = core_num_in_reduce,
        .is_mcast_sender = is_mcast_sender,
        .mcast_start_x = mcast_start_x,
        .mcast_start_y = mcast_start_y,
        .mcast_end_x = mcast_end_x,
        .mcast_end_y = mcast_end_y,
        .tree_reduction_info = tree_reduction_info,
    };

#elif defined(COMPILE_FOR_TRISC)
    constexpr uint32_t num_tree_reduction_steps = get_named_compile_time_arg_val("num_tree_reduction_steps");
    uint32_t arg_idx = 0;
    uint32_t do_reduce = get_arg_val<uint32_t>(arg_idx++);
    uint32_t do_output = get_arg_val<uint32_t>(arg_idx++);
    uint32_t cur_head = get_arg_val<uint32_t>(arg_idx++);
    uint32_t cur_batch = get_arg_val<uint32_t>(arg_idx++);
    uint32_t core_num_in_reduce = get_arg_val<uint32_t>(arg_idx++);
    uint32_t core_num_in_output = get_arg_val<uint32_t>(arg_idx++);
    uint32_t is_sender_after_reduce = get_arg_val<uint32_t>(arg_idx++);
    tt_l1_ptr uint32_t* tree_reduction_info = (tt_l1_ptr uint32_t*)(get_arg_addr(arg_idx));
    arg_idx += num_tree_reduction_steps * 2;

    deepseek_b1_ops::FlashMLADecode::ComputeArgs args{
        .pos_addr = get_common_arg_val<uint32_t>(0),
        .do_reduce = do_reduce,
        .do_output = do_output,
        .cur_head = cur_head,
        .cur_batch = cur_batch,
        .core_num_in_reduce = core_num_in_reduce,
        .core_num_in_output = core_num_in_output,
        .is_sender_after_reduce = is_sender_after_reduce,
        .tree_reduction_info = tree_reduction_info,
    };
#endif

    deepseek_b1_ops::FlashMLADecode::Op op;
    op(args);
}
