from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from core.logging import logger
from services.srv_neo4j import neo4j_service
from services.srv_preprocessing import data_process_service
from methods.FCI.graph_init import initialize_ts_graph

import torch
from methods.FCI.ci_test import anltsm_ci_test_torch

router = APIRouter()

def get_aligned_data(nodes, all_dfs):
    """
    Đi qua tất cả các khoảng thời gian (dfs) độc lập, tìm các period
    có chứa tất cả mốc thời gian yêu cầu trong `nodes`.
    Trả về list các Tensor shape (B,) - với B là số periods hợp lệ.
    """
    valid_df_indices = []
    for i, df in enumerate(all_dfs):
        is_valid = True
        for (var, t) in nodes:
            if df[df['time_step'] == t].empty:
                is_valid = False
                break
        if is_valid:
            valid_df_indices.append(i)
            
    if not valid_df_indices:
        return None
        
    tensors = []
    for (var, t) in nodes:
        vals = []
        for i in valid_df_indices:
            row = all_dfs[i][all_dfs[i]['time_step'] == t]
            vals.append(row.iloc[0][var])
        tensors.append(torch.tensor(vals, dtype=torch.float32))
        
    return tensors


def prepare_tensors(target_node, source_node, condition_nodes, all_vars, max_lag, all_dfs):
    """
    Tạo các cấu trúc Z_t và Z_lag phù hợp với kiến trúc ANLTSM_AdditiveTorchModel.
    - M0: Không chứa source_node
    - M1: M0 + source_node 
    """
    all_req_nodes = [target_node, source_node] + condition_nodes
    aligned_data = get_aligned_data(all_req_nodes, all_dfs)
    
    # Cần tối thiểu vài mẫu (ví dụ: bèo nhất 5 mẫu) để không bị overfit vô lý
    if aligned_data is None or len(aligned_data[0]) < 5:
        return None
        
    y_tensor = aligned_data[0].unsqueeze(1)    # (B, 1)
    source_tensor = aligned_data[1]            # (B,)
    cond_tensors = aligned_data[2:]            # List of (B,)
    
    batch = y_tensor.shape[0]
    d = len(all_vars)
    
    z_t_0 = torch.zeros((batch, d))
    z_lag_0 = torch.zeros((batch, d, max_lag))
    z_t_1 = torch.zeros((batch, d))
    z_lag_1 = torch.zeros((batch, d, max_lag))
    
    target_time = target_node[1]
    
    def populate(node, tensor_val, t_Z, lag_Z):
        var, time = node
        p = all_vars.index(var)
        l = target_time - time
        
        if l == 0:
            t_Z[:, p] = tensor_val
        elif 1 <= l <= max_lag:
            lag_Z[:, p, l-1] = tensor_val

    # 1. Fill M0 (CHỈ chứa tập Z - condition_nodes)
    for node, t_val in zip(condition_nodes, cond_tensors):
        populate(node, t_val, z_t_0, z_lag_0)
        
    # 2. Fill M1 (Bao gồm M0 + Nhồi thêm source_node X)
    z_t_1.copy_(z_t_0)
    z_lag_1.copy_(z_lag_0)
    populate(source_node, source_tensor, z_t_1, z_lag_1)
    
    return y_tensor, z_t_0, z_lag_0, z_t_1, z_lag_1


@router.post("")
def run_anltsm_algo():
    logger.info(f"[ANLTSM] Bắt đầu chạy ANLTSM pipeline")

    all_dfs = data_process_service.dfs_grouped_by_time_period
    if not all_dfs:
        raise HTTPException(status_code=400, detail="Chưa có dữ liệu time_period")
        
    test_df = all_dfs[0]
    variables = data_process_service.human_vars + data_process_service.env_vars
    logger.info(f"[ANLTSM] Variables: {variables}")

    timesteps = test_df["time_step"].unique()
    # Demo: dùng 10 mốc thời gian đầu tiên để không chạy quá lâu
    if len(timesteps) > 10:
        timesteps = timesteps[:10]
    
    max_lag = 1

    # Bước 1: Khởi tạo đồ thị
    graph = initialize_ts_graph(
        variables=variables,
        timesteps=timesteps,
        max_lag=max_lag
    )
    logger.info(f"[ANLTSM] Đồ thị ban đầu: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
    
    # Bước 2: Duyệt pipeline cắt cạnh
    edges_to_check = list(graph.edges())
    removed_count = 0
    
    for u, v in edges_to_check:
        u_var, u_time = u
        v_var, v_time = v
        
        # Nếu theo chiều thời gian, v luôn >= u. Tránh test các lag lớn hơn định nghĩa
        if v_time - u_time < 0 or v_time - u_time > max_lag:
            continue
            
        # Tìm tập Z điều kiện: Lấy thử 1 node hàng xóm kề của u (trừ v)
        neighbors = list(set(list(graph.successors(u)) + list(graph.predecessors(u))) - {v, u})
        z_node = neighbors[0] if neighbors else None
        
        condition_nodes = [z_node] if z_node else []
        z_desc = f"[{z_node[0]}_{z_node[1]}]" if z_node else "[]"
        
        # Chuyển hoá dữ liệu thành Tensors khớp với architecture bạn đã build
        tensors = prepare_tensors(
            target_node=v, 
            source_node=u, 
            condition_nodes=condition_nodes, 
            all_vars=variables, 
            max_lag=max_lag, 
            all_dfs=all_dfs
        )
        
        if tensors is None:
            continue
            
        y_tensor, z_t_0, z_lag_0, z_t_1, z_lag_1 = tensors
        d = len(variables)
        
        try:
            # Gọi F-test
            f_stat, p_value = anltsm_ci_test_torch(
                y=y_tensor,
                z_t_0=z_t_0,
                z_lag_0=z_lag_0,
                z_t_1=z_t_1,
                z_lag_1=z_lag_1,
                d=d,
                lag=max_lag,
                epochs=40,  # Train lướt 40 epochs cho demo
                lr=0.02
            )
            
            # P-value > 0 -> độc lập
            if p_value > 0.05:
                # XÓA CẠNH
                graph.remove_edge(u, v)
                removed_count += 1
                logger.info(f"Đã xóa cạnh: {u_var}_{u_time} -> {v_var}_{v_time} (bác bỏ với điều kiện z={z_desc}, p-value={p_value:.4f})")
                
        except Exception as e:
            logger.error(f"Lỗi CI test edge {u}->{v}: {e}")
            continue

    logger.info(f"[ANLTSM] Xong chu trình cắt cạnh. Đã xóa {removed_count} cạnh.")

    # Bước 3: Đẩy kết quả cuối lên Neo4j
    neo4j_service.save_ts_graph(graph, clear_existing=True)
    
    return {
        "status": "success",
        "message": f"Hoàn thành CI test pipeline, đã cắt bộ {removed_count} cạnh.",
        "data": {
            "summary": {
                "total_nodes": graph.number_of_nodes(),
                "remaining_edges": graph.number_of_edges(),
                "removed_edges": removed_count
            }
        }
    }