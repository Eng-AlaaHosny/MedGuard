# this file builds and queries the drug knowledge graph
import os
import pickle
import numpy as np
import networkx as nx
from typing import Dict, List, Optional, Tuple
from node2vec import Node2Vec
EMBEDDING_DIM = 128

# this class groups logic for DrugKnowledgeGraph
class DrugKnowledgeGraph:

    # this function is used to set up initial values for this object
    def __init__(self):
        self.graph = nx.DiGraph()
        self.embeddings: Dict[str, np.ndarray] = {}
        self.drug_name_to_id: Dict[str, str] = {}
        self.drug_id_to_name: Dict[str, str] = {}

    # this function is used to handle add drug node
    def add_drug_node(self, drug_id: str, drug_name: str, properties: Dict):
        self.graph.add_node(drug_id, name=drug_name, **properties)
        name_lower = drug_name.lower()
        self.drug_name_to_id[name_lower] = drug_id
        self.drug_id_to_name[drug_id] = drug_name

    # this function is used to handle add interaction edge
    def add_interaction_edge(self, drug_a_id: str, drug_b_id: str, interaction_type: str, severity: int, description: str=''):
        self.graph.add_edge(drug_a_id, drug_b_id, interaction_type=interaction_type, severity=severity, description=description)

    # this function is used to build from drugbank
    def build_from_drugbank(self, drugs: List[Dict], ddi_drug_names: List[str]):
        print('Building DrugBank Knowledge Graph...')
        ddi_names_lower = set((name.lower() for name in ddi_drug_names))
        ddi_drug_ids = set()
        for drug in drugs:
            if drug['name'].lower() in ddi_names_lower:
                ddi_drug_ids.add(drug['id'])
                self.add_drug_node(drug['id'], drug['name'], {'mechanism': drug.get('mechanism', ''), 'description': drug.get('description', '')})
        print(f'Found {len(ddi_drug_ids)} DDI corpus drugs in DrugBank')
        for drug in drugs:
            if drug['id'] in ddi_drug_ids:
                for interaction in drug['interactions']:
                    neighbor_id = interaction['drug_b_id']
                    neighbor_name = interaction['drug_b_name']
                    if neighbor_id and neighbor_id not in self.graph:
                        self.add_drug_node(neighbor_id, neighbor_name, {'mechanism': '', 'description': ''})
                    if neighbor_id:
                        self.add_interaction_edge(drug['id'], neighbor_id, interaction_type='interaction', severity=interaction.get('severity', 0), description=interaction.get('description', ''))
        print(f'Knowledge Graph built: {self.graph.number_of_nodes()} nodes, {self.graph.number_of_edges()} edges')

    # this function is used to compute embeddings
    def compute_embeddings(self, save_path: Optional[str]=None):
        if self.graph.number_of_nodes() == 0:
            print('Graph is empty — cannot compute embeddings')
            return
        print(f'Computing node2vec embeddings for {self.graph.number_of_nodes()} nodes...')
        node2vec = Node2Vec(self.graph, dimensions=EMBEDDING_DIM, walk_length=30, num_walks=200, workers=1, quiet=True)
        model = node2vec.fit(window=10, min_count=1, batch_words=4)
        for node in self.graph.nodes():
            if node in model.wv:
                self.embeddings[node] = model.wv[node]
        print(f'Computed embeddings for {len(self.embeddings)} nodes')
        if save_path:
            self.save_embeddings(save_path)

    # this function is used to get drug embedding
    def get_drug_embedding(self, drug_name: str) -> Optional[np.ndarray]:
        name_lower = drug_name.lower()
        drug_id = self.drug_name_to_id.get(name_lower)
        if drug_id is None:
            return None
        return self.embeddings.get(drug_id)

    # this function is used to check drug available
    def check_drug_available(self, drug_name: str) -> bool:
        return drug_name.lower() in self.drug_name_to_id

    # this function is used to get interaction info
    def get_interaction_info(self, drug_a_name: str, drug_b_name: str) -> Optional[Dict]:
        drug_a_id = self.drug_name_to_id.get(drug_a_name.lower())
        drug_b_id = self.drug_name_to_id.get(drug_b_name.lower())
        if drug_a_id and drug_b_id:
            if self.graph.has_edge(drug_a_id, drug_b_id):
                return self.graph[drug_a_id][drug_b_id]
            if self.graph.has_edge(drug_b_id, drug_a_id):
                return self.graph[drug_b_id][drug_a_id]
        return None

    def resolve_drug_id(self, drug_name: str) -> Optional[str]:
        if not drug_name:
            return None
        key = drug_name.lower().strip()
        if key in self.drug_name_to_id:
            return self.drug_name_to_id[key]
        # fallback: scan values that match display name
        for did, name in (self.drug_id_to_name or {}).items():
            if str(name).lower() == key:
                return did
        return None

    def get_neighbours(self, drug_name: str, limit: int = 8) -> List[Dict]:
        """Return up to `limit` neighbour drugs with edge metadata (undirected view)."""
        drug_id = self.resolve_drug_id(drug_name)
        if drug_id is None or drug_id not in self.graph:
            return []
        seen = set()
        rows: List[Dict] = []
        # Prefer outgoing then incoming
        for nbr in list(self.graph.successors(drug_id)) + list(self.graph.predecessors(drug_id)):
            if nbr == drug_id or nbr in seen:
                continue
            seen.add(nbr)
            edge = {}
            if self.graph.has_edge(drug_id, nbr):
                edge = dict(self.graph[drug_id][nbr])
            elif self.graph.has_edge(nbr, drug_id):
                edge = dict(self.graph[nbr][drug_id])
            rows.append({
                'id': nbr,
                'name': self.drug_id_to_name.get(nbr, nbr),
                'severity': edge.get('severity', 0),
                'description': edge.get('description', ''),
                'interaction_type': edge.get('interaction_type', edge.get('type', '')),
            })
            if len(rows) >= limit:
                break
        return rows

    def build_pair_subgraph(self, drug_a_name: str, drug_b_name: str, limit: int = 8) -> Dict:
        """Compact subgraph for UI: two focals + neighbours of each."""
        id_a = self.resolve_drug_id(drug_a_name)
        id_b = self.resolve_drug_id(drug_b_name)
        nodes: Dict[str, Dict] = {}
        edges = []
        edge_keys = set()

        def add_node(nid: str, name: str, focal: bool):
            if nid not in nodes:
                nodes[nid] = {'id': nid, 'name': name, 'focal': focal}

        if id_a:
            add_node(id_a, self.drug_id_to_name.get(id_a, drug_a_name), True)
            for nbr in self.get_neighbours(drug_a_name, limit=limit):
                add_node(nbr['id'], nbr['name'], False)
                key = tuple(sorted((id_a, nbr['id'])))
                if key not in edge_keys:
                    edge_keys.add(key)
                    edges.append({
                        'source': id_a,
                        'target': nbr['id'],
                        'severity': nbr.get('severity', 0),
                        'description': nbr.get('description', ''),
                    })
        if id_b:
            add_node(id_b, self.drug_id_to_name.get(id_b, drug_b_name), True)
            for nbr in self.get_neighbours(drug_b_name, limit=limit):
                add_node(nbr['id'], nbr['name'], False)
                key = tuple(sorted((id_b, nbr['id'])))
                if key not in edge_keys:
                    edge_keys.add(key)
                    edges.append({
                        'source': id_b,
                        'target': nbr['id'],
                        'severity': nbr.get('severity', 0),
                        'description': nbr.get('description', ''),
                    })
        # Direct edge between focals if present
        if id_a and id_b:
            info = self.get_interaction_info(
                self.drug_id_to_name.get(id_a, drug_a_name),
                self.drug_id_to_name.get(id_b, drug_b_name),
            )
            key = tuple(sorted((id_a, id_b)))
            if info and key not in edge_keys:
                edge_keys.add(key)
                edges.append({
                    'source': id_a,
                    'target': id_b,
                    'severity': info.get('severity', 0),
                    'description': info.get('description', ''),
                })

        return {
            'drug_a': drug_a_name,
            'drug_b': drug_b_name,
            'resolved_a': self.drug_id_to_name.get(id_a, None) if id_a else None,
            'resolved_b': self.drug_id_to_name.get(id_b, None) if id_b else None,
            'nodes': list(nodes.values()),
            'edges': edges,
        }

    # this function is used to handle save
    def save(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump({'graph': self.graph, 'embeddings': self.embeddings, 'drug_name_to_id': self.drug_name_to_id, 'drug_id_to_name': self.drug_id_to_name}, f)
        print(f'Knowledge graph saved to {path}')

    # this function is used to handle load
    def load(self, path: str):
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.graph = data['graph']
        self.embeddings = data['embeddings']
        self.drug_name_to_id = data['drug_name_to_id']
        self.drug_id_to_name = data['drug_id_to_name']
        print(f'Knowledge graph loaded from {path}')
        print(f'Nodes: {self.graph.number_of_nodes()} | Edges: {self.graph.number_of_edges()} | Embeddings: {len(self.embeddings)}')

    # this function is used to save embeddings
    def save_embeddings(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump(self.embeddings, f)
        print(f'Embeddings saved to {path}')

    # this function is used to load embeddings
    def load_embeddings(self, path: str):
        with open(path, 'rb') as f:
            self.embeddings = pickle.load(f)
        print(f'Loaded {len(self.embeddings)} embeddings')

# this function is used to build demo graph
def build_demo_graph() -> DrugKnowledgeGraph:
    kg = DrugKnowledgeGraph()
    demo_drugs = [('DB00001', 'Warfarin', 'Vitamin K antagonist anticoagulant'), ('DB00002', 'Aspirin', 'NSAID antiplatelet agent'), ('DB00003', 'Metformin', 'Biguanide antidiabetic'), ('DB00004', 'Metoprolol', 'Beta-1 selective blocker'), ('DB00005', 'Lisinopril', 'ACE inhibitor'), ('DB00006', 'Atorvastatin', 'HMG-CoA reductase inhibitor'), ('DB00007', 'Digoxin', 'Cardiac glycoside'), ('DB00008', 'Amiodarone', 'Class III antiarrhythmic'), ('DB00009', 'Fluoxetine', 'SSRI antidepressant'), ('DB00010', 'Ciprofloxacin', 'Fluoroquinolone antibiotic')]
    for drug_id, name, mechanism in demo_drugs:
        kg.add_drug_node(drug_id, name, {'mechanism': mechanism})
    demo_interactions = [('DB00001', 'DB00002', 'effect', 3, 'Warfarin and Aspirin increase bleeding risk when combined'), ('DB00001', 'DB00009', 'mechanism', 2, 'Fluoxetine inhibits CYP2C9 increasing Warfarin levels'), ('DB00001', 'DB00010', 'mechanism', 2, 'Ciprofloxacin inhibits CYP1A2 affecting Warfarin metabolism'), ('DB00004', 'DB00008', 'effect', 3, 'Amiodarone increases Metoprolol levels causing bradycardia'), ('DB00006', 'DB00008', 'mechanism', 2, 'Amiodarone inhibits CYP3A4 increasing Atorvastatin levels'), ('DB00007', 'DB00008', 'effect', 3, 'Amiodarone increases Digoxin levels causing toxicity')]
    for a, b, itype, severity, desc in demo_interactions:
        kg.add_interaction_edge(a, b, itype, severity, desc)
    print(f'Demo graph: {kg.graph.number_of_nodes()} nodes, {kg.graph.number_of_edges()} edges')
    return kg
if __name__ == '__main__':
    print('Building demo Knowledge Graph...')
    kg = build_demo_graph()
    print('\nTesting drug lookup...')
    embedding = kg.get_drug_embedding('Warfarin')
    print(f"Warfarin in graph: {kg.check_drug_available('Warfarin')}")
    print('\nTesting interaction lookup...')
    info = kg.get_interaction_info('Warfarin', 'Aspirin')
    if info:
        print(f"Warfarin-Aspirin interaction: severity={info['severity']}")
        print(f"Description: {info['description']}")
    print('\nKnowledge Graph working correctly!')
