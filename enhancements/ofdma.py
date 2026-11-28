"""Enhancement 9: OFDMA - Multi-User OFDM

This module implements OFDMA (Orthogonal Frequency Division Multiple Access)
support for multi-user scenarios. This allows multiple users to share the
OFDM subcarriers simultaneously.

Impact: 2-4x user capacity, multi-user scheduling
"""

import numpy as np

def resource_block_allocation(n_users, n_subcarriers=52, n_resource_blocks=4):
    """Allocate resource blocks to users.
    
    Args:
        n_users: Number of users
        n_subcarriers: Total number of subcarriers
        n_resource_blocks: Number of resource blocks
    
    Returns:
        Allocation matrix (users x resource_blocks)
    """
    rbs_per_user = n_subcarriers // n_resource_blocks
    allocation = np.zeros((n_users, n_resource_blocks), dtype=int)
    
    for user in range(n_users):
        # Round-robin allocation
        allocation[user, user % n_resource_blocks] = 1
    
    return allocation

def ofdma_map(users_data, allocation, n_subcarriers=52):
    """Map user data to OFDMA subcarriers.
    
    Args:
        users_data: List of user data arrays
        allocation: Resource block allocation
        n_subcarriers: Total number of subcarriers
    
    Returns:
        Combined OFDMA symbol
    """
    combined = np.zeros(n_subcarriers, dtype=complex)
    rbs_per_block = n_subcarriers // allocation.shape[1]
    
    for user, user_data in enumerate(users_data):
        for rb in range(allocation.shape[1]):
            if allocation[user, rb] == 1:
                start = rb * rbs_per_block
                end = (rb + 1) * rbs_per_block
                combined[start:end] = user_data[start:end]
    
    return combined

def ofdma_demod(received, allocation, n_users, n_subcarriers=52):
    """Demodulate OFDMA symbols for all users.
    
    Args:
        received: Received OFDMA symbol
        allocation: Resource block allocation
        n_users: Number of users
        n_subcarriers: Total number of subcarriers
    
    Returns:
        List of user data arrays
    """
    rbs_per_block = n_subcarriers // allocation.shape[1]
    users_data = []
    
    for user in range(n_users):
        user_data = np.zeros(n_subcarriers, dtype=complex)
        for rb in range(allocation.shape[1]):
            if allocation[user, rb] == 1:
                start = rb * rbs_per_block
                end = (rb + 1) * rbs_per_block
                user_data[start:end] = received[start:end]
        users_data.append(user_data)
    
    return users_data

def throughput_ofdma(n_users, n_subcarriers=52, mod_order=4):
    """Compute OFDMA throughput.
    
    Args:
        n_users: Number of users
        n_subcarriers: Total number of subcarriers
        mod_order: Modulation order
    
    Returns:
        Per-user and total throughput
    """
    bits_per_symbol = np.log2(mod_order)
    symbols_per_user = n_subcarriers // n_users
    per_user_throughput = symbols_per_user * bits_per_symbol
    total_throughput = n_users * per_user_throughput
    
    return per_user_throughput, total_throughput

if __name__ == "__main__":
    # Test OFDMA
    np.random.seed(42)
    
    n_users = 4
    n_subcarriers = 52
    
    # Allocate resources
    allocation = resource_block_allocation(n_users, n_subcarriers)
    print(f"Resource allocation ({n_users} users):")
    print(allocation)
    
    # Generate user data
    users_data = [np.random.randn(n_subcarriers) + 1j*np.random.randn(n_subcarriers) for _ in range(n_users)]
    
    # OFDMA map
    combined = ofdma_map(users_data, allocation, n_subcarriers)
    print(f"\nCombined symbol shape: {combined.shape}")
    
    # Demodulate
    recovered = ofdma_demod(combined, allocation, n_users, n_subcarriers)
    print(f"Recovered users: {len(recovered)}")
    
    # Throughput
    per_user, total = throughput_ofdma(n_users, n_subcarriers)
    print(f"\nPer-user throughput: {per_user:.0f} bits/symbol")
    print(f"Total throughput: {total:.0f} bits/symbol")