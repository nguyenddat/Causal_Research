import networkx as nx
from typing import List

def initialize_ts_graph(variables: List[str], timesteps: List[int], max_lag: int) -> nx.DiGraph:
    G = nx.DiGraph()
    
    # Node: (biến, time)
    for t in timesteps:
        for var in variables:
            G.add_node((var, t))
            
    # Edges
    for t in timesteps:
        for var in variables:
            # Self-loops: X{t-1} -> X{t}
            if t >= 1:
                G.add_edge((var, t - 1), (var, t), edge_type='self_lag')
            
            # Cross-causality: Y{t-k} -> X{t}
            for other_var in variables:
                if var == other_var:
                    continue
                
                # Xác định điểm bắt đầu của độ trễ
                start_lag_time = max(0, t - max_lag)
                for lag_t in range(start_lag_time, t + 1):
                    G.add_edge((other_var, lag_t), (var, t), edge_type='cross')
                    
    return G