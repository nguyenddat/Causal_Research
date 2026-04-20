from typing import Optional

from neo4j import GraphDatabase

from core.logging import logger
from core.setting import settings

class Neo4jService:
    def __init__(
        self, 
        uri: Optional[str] = None, 
        user: Optional[str] = None, 
        password: Optional[str] = None,
        recreate: bool = False
    ):
        self.uri = uri or settings.neo4j_uri
        self.user = user or settings.neo4j_user
        self.password = password or settings.neo4j_password
        self.driver = None
    
    def close(self) -> None:
        if self.driver:
            self.driver.close()
            logger.info("Đã đóng kết nối Neo4j")

    def connect(self) -> tuple[bool, str]:
        try:
            self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
            self.driver.verify_connectivity()
            logger.info("Neo4j connection successful")
            return True, "Neo4j connection successful"
        except Exception as e:
            logger.error(f"Neo4j connection failed: {e}")
            return False, str(e)
            
    def save_ts_graph(self, G, clear_existing: bool = True):
        if not self.driver:
            self.connect()

        # Trích xuất nodes từ đồ thị networkx
        nodes = [{"name": str(n[0]), "time": int(n[1])} for n in G.nodes()]
        
        # Trích xuất edges phân loại theo type
        self_edges = []
        cross_edges = []
        for u, v, data in G.edges(data=True):
            edge_info = {
                "source_name": str(u[0]),
                "source_time": int(u[1]),
                "dest_name": str(v[0]),
                "dest_time": int(v[1])
            }
            if data.get("edge_type") == "self_lag":
                self_edges.append(edge_info)
            else:
                cross_edges.append(edge_info)

        with self.driver.session() as session:
            if clear_existing:
                session.run("MATCH (n:Variable) DETACH DELETE n")
                logger.info("Đã xóa graph (Variable) cũ trong Neo4j")

            # 1. Tạo node
            node_query = """
            UNWIND $nodes AS node
            CREATE (n:Variable {name: node.name, time: node.time, node_id: node.name + '_' + toString(node.time)})
            """
            session.run(node_query, nodes=nodes)
            
            # 2. Tạo cạnh self_lag
            if self_edges:
                edge_query_self = """
                UNWIND $edges AS edge
                MATCH (source:Variable {name: edge.source_name, time: edge.source_time})
                MATCH (dest:Variable {name: edge.dest_name, time: edge.dest_time})
                CREATE (source)-[:SELF_LAG]->(dest)
                """
                session.run(edge_query_self, edges=self_edges)
                
            # 3. Tạo cạnh cross-causality
            if cross_edges:
                edge_query_cross = """
                UNWIND $edges AS edge
                MATCH (source:Variable {name: edge.source_name, time: edge.source_time})
                MATCH (dest:Variable {name: edge.dest_name, time: edge.dest_time})
                CREATE (source)-[:CROSS]->(dest)
                """
                session.run(edge_query_cross, edges=cross_edges)

            logger.info(f"Đã lưu thành công Time Series Graph vào Neo4j: {len(nodes)} nodes, {len(self_edges)} self_lag edges, {len(cross_edges)} cross edges")

neo4j_service = Neo4jService(recreate=True)

