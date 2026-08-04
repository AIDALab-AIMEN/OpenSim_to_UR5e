import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def find_point_on_plane(a, b, d, d_prime, u, c=None):
    """
    Finds a 3D point x satisfying:
    ||x - a|| = d
    ||x - b|| = d'
    u · x = 0
    
    If two solutions exist, returns the solution closest to reference point c.
    
    Parameters:
    a, b: 3D points (numpy arrays or lists)
    d, d_prime: Target distances
    u: Normal vector of the target plane
    c: Reference point for disambiguating between dual solutions (optional)
    
    Returns:
    x: Solution point
    """
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    u = np.array(u, dtype=float)
    
    # Normalize plane normal vector u
    u = u / np.linalg.norm(u)
    
    # Analytical intersection of two spheres
    ab = b - a
    dist_ab = np.linalg.norm(ab)
    
    # Verify sphere intersection condition
    if dist_ab > d + d_prime or dist_ab < abs(d - d_prime):
        raise ValueError("Spheres do not intersect: incompatible distance constraints.")
    
    # Distance from point 'a' to the intersection circle plane along vector ab
    h = (d**2 - d_prime**2 + dist_ab**2) / (2 * dist_ab)
    
    # Center of the intersection circle
    circle_center = a + (h / dist_ab) * ab
    
    # Radius of the intersection circle
    circle_radius = np.sqrt(d**2 - h**2)
    
    # Construct orthogonal basis for the circle plane
    if abs(np.dot(ab, u)) < 1e-10:
        v1 = np.cross(ab, u)
        v1 = v1 / np.linalg.norm(v1)
        v2 = np.cross(v1, ab)
        v2 = v2 / np.linalg.norm(v2)
    else:
        v1 = np.cross(ab, u)
        if np.linalg.norm(v1) < 1e-10:
            temp = np.array([1, 0, 0]) if abs(ab[0]) < 1e-10 else np.array([0, 1, 0])
            v1 = np.cross(ab, temp)
            v1 = v1 / np.linalg.norm(v1)
            v2 = np.cross(v1, ab)
            v2 = v2 / np.linalg.norm(v2)
        else:
            v1 = v1 / np.linalg.norm(v1)
            v2 = np.cross(v1, ab)
            v2 = v2 / np.linalg.norm(v2)
    
    u_center = np.dot(u, circle_center)
    u_v1 = np.dot(u, v1)
    u_v2 = np.dot(u, v2)
    
    if abs(circle_radius) < 1e-10:
        if abs(u_center) < 1e-10:
            return circle_center
        else:
            raise ValueError("No valid solution found.")
    
    norm_coeff = np.sqrt(u_v1**2 + u_v2**2)
    
    if norm_coeff < 1e-10:
        if abs(u_center) < 1e-10:
            if c is not None:
                c = np.array(c)
                def distance_to_c(theta):
                    x = circle_center + circle_radius * (np.cos(theta)*v1 + np.sin(theta)*v2)
                    return np.linalg.norm(x - c)
                
                result = minimize(distance_to_c, 0)
                theta = result.x[0]
                return circle_center + circle_radius * (np.cos(theta)*v1 + np.sin(theta)*v2)
            else:
                return circle_center + circle_radius * v1
        else:
            raise ValueError("No solution: target plane does not intersect the circle.")
    
    gamma = -u_center / circle_radius
    
    if abs(gamma) > norm_coeff + 1e-10:
        raise ValueError(f"No solution: |gamma| = {abs(gamma)} > {norm_coeff}")
    
    phase_phi = np.arctan2(u_v2, u_v1)
    delta_angle = np.arccos(gamma / norm_coeff)
    theta1 = phase_phi - delta_angle
    theta2 = phase_phi + delta_angle
    
    x1 = circle_center + circle_radius * (np.cos(theta1)*v1 + np.sin(theta1)*v2)
    x2 = circle_center + circle_radius * (np.cos(theta2)*v1 + np.sin(theta2)*v2)
    
    assert abs(np.dot(u, x1)) < 1e-10
    assert abs(np.dot(u, x2)) < 1e-10
    
    if c is not None:
        c = np.array(c)
        dist1 = np.linalg.norm(x1 - c)
        dist2 = np.linalg.norm(x2 - c)
        return x1 if dist1 < dist2 else x2
    else:
        return x1, x2

# Alias for backwards compatibility
encontrar_punto_en_plano = find_point_on_plane

def verify_solution(x, a, b, d, d_prime, u):
    """Verifies that point x satisfies all geometric constraints."""
    print(f"||x - a|| = {np.linalg.norm(x - a):.6f} (target: {d})")
    print(f"||x - b|| = {np.linalg.norm(x - b):.6f} (target: {d_prime})")
    print(f"u · x     = {np.dot(u, x):.6f} (target: 0)")
    return (abs(np.linalg.norm(x - a) - d) < 1e-6 and
            abs(np.linalg.norm(x - b) - d_prime) < 1e-6 and
            abs(np.dot(u, x)) < 1e-6)

if __name__ == "__main__":
    a_pt = np.array([0, 0, 0])
    b_pt = np.array([5, 0, 0])
    dist_d = 3
    dist_d_prime = 4
    u_normal = np.array([0, 0, 1])
    c_ref = np.array([1, 10, 0])
    
    try:
        x_sol = find_point_on_plane(a_pt, b_pt, dist_d, dist_d_prime, u_normal, c_ref)
        print(f"Solution point: {x_sol}")
        print("\nVerification:")
        verify_solution(x_sol, a_pt, b_pt, dist_d, dist_d_prime, u_normal)
    except ValueError as err:
        print(f"Error: {err}")
