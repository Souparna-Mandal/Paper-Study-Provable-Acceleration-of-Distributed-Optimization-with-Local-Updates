import numpy as np
import random


def generate_graph_erdos_renyl(p_edge: int, K:int):
    """Generate a Combination Matrix of a Graph based on the Erdos-renyl rule with a probability p.

    Args:
        p_edge (int): probability of an edge between agents
        K (int): number of agents

    Returns:
        lambda_2, C: (float, np.ndarray.shape(K,K)) we return the mixing rate and the Metropolis Rule constructed combination Matrix
    """
    lambda_2 = 1.0 
    while lambda_2 > 0.9999: # Keep trying till we get a mixing rate that converges, i.e. the graph is fully connected
        C = np.zeros(shape=(K,K))
        
        # Generating the adjacency matrix
        for l in range(K):
            for k in range(l+1,K): # only need to traverse upper diagnonal 
                proba = random.random()
                success = 1 if proba < p_edge else 0
                C[l,k] = success
                C[k,l] = success
        
        n = C @ np.ones((K,)) # gives us the in degrees 
        A = np.zeros(shape=(K,K))
        
        # Metropolis rule construction 
        # setting non-diag elements
        for l in range(K):
            for k in range(l+1,K): # only need to traverse upper diagnonal 
                if (n[k]> 0 or n[l] > 0) and (C[l,k] == 1): 
                    ele = 1.0 / max(n[k], n[l])
                    A[l,k] = ele
                    A[k,l] = ele
                    
        degrees = A @ np.ones((K,))
        # setting diag elements
        for k in range(K):
            A[k,k] = 1 - degrees[k]
        
        lambda_2 = np.linalg.eigvalsh(A)[-2] # second largest eigen value
    
    return lambda_2, A # mixing rate and mixing matrix 

def generate_graph_all_to_all(K: int):
    """Generate a Combination Matrix for a fully connected (all-to-all) graph.

    Every agent is connected to every other agent. Edge weights are 1/(K-1), as Degree per Node is K-1

    Args:
        K (int): number of agents

    Returns:
        lambda_2, A: (float, np.ndarray shape (K,K)) mixing rate and
                     Metropolis combination matrix
    """
    # All-to-all adjacency: every pair connected, degree = K-1 for all nodes
    C = np.ones((K, K)) - np.eye(K)
    n = C @ np.ones((K,))  # degrees, all equal to K-1

    A = np.zeros((K, K))
    for l in range(K):
        for k in range(l + 1, K):
            ele = 1.0 / max(n[l], n[k])  # = 1/(K-1) for all edges
            A[l, k] = ele
            A[k, l] = ele

    degrees = A @ np.ones((K,))
    for k in range(K):
        A[k, k] = 1 - degrees[k]  # = 0 for all-to-all

    lambda_2 = np.linalg.eigvalsh(A)[-2]
    return lambda_2, A


def generate_graph_ring(K: int):
    """Generate a Combination Matrix for a ring (cycle) graph.

    Each agent is connected only to its two immediate neighbours (left and right),
    wrapping around. Edge weights are thus 1/2

    Args:
        K (int): number of agents (must be >= 3 for a valid ring)

    Returns:
        lambda_2, A: (float, np.ndarray shape (K,K)) mixing rate and
                     Metropolis combination matrix
    """
    # Ring adjacency: each node connects to (k-1)%K and (k+1)%K
    C = np.zeros((K, K))
    for k in range(K):
        C[k, (k + 1) % K] = 1
        C[(k + 1) % K, k] = 1

    n = C @ np.ones((K,))  # degrees, all equal to 2

    A = np.zeros((K, K))
    for l in range(K):
        for k in range(l + 1, K):
            if C[l, k] == 1:
                ele = 1.0 / max(n[l], n[k])  # = 1/2 for all ring edges
                A[l, k] = ele
                A[k, l] = ele

    degrees = A @ np.ones((K,))
    for k in range(K):
        A[k, k] = 1 - degrees[k] 

    lambda_2 = np.linalg.eigvalsh(A)[-2]
    return lambda_2, A
    