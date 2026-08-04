import numpy as np
import math

def compute_angle_and_magnitude(a, b, c):
    """
    Computes the interior angle between vectors AB and BC, and the magnitude of vector BC.
    
    Args:
        a, b, c: Original 2D or 3D points (tuples, lists, or numpy arrays)
    
    Returns:
        angle_deg: Angle in degrees between vectors
        magnitude_bc: Length of vector BC
        is_2d: Boolean indicating if input points are 2D
    """
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    
    ab = b - a
    bc = c - b
    
    magnitude_bc = np.linalg.norm(bc)
    
    dot_product = np.dot(ab, bc)
    mag_ab = np.linalg.norm(ab)
    mag_bc = np.linalg.norm(bc)
    
    cos_angle = dot_product / (mag_ab * mag_bc)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    angle_rad = np.arccos(cos_angle)
    angle_deg = np.degrees(angle_rad)
    
    is_2d = len(a) == 2
    
    return angle_deg, magnitude_bc, is_2d

# Backwards compatibility alias
calcular_angulo_y_magnitud = compute_angle_and_magnitude


def compute_third_point(a_prime, b_prime, angle_deg, magnitude_bc, is_2d=True, orientation='auto'):
    """
    Computes point c' maintaining the same interior angle with vector a'b' and magnitude as BC.
    
    Args:
        a_prime, b_prime: Base points defining vector a'b'
        angle_deg: Target angle in degrees
        magnitude_bc: Target magnitude for segment b'c'
        is_2d: True for 2D computation, False for 3D
        orientation: 'auto', 'left', or 'right' rotation orientation
    
    Returns:
        c_prime: Calculated 3D/2D point
    """
    a_prime = np.array(a_prime)
    b_prime = np.array(b_prime)
    
    ab_prime = b_prime - a_prime
    mag_ab_prime = np.linalg.norm(ab_prime)
    if mag_ab_prime < 1e-10:
        raise ValueError("Vector a'b' has zero magnitude.")
    
    ab_prime_unit = ab_prime / mag_ab_prime
    
    if is_2d:
        angle_rad = math.radians(angle_deg)
        if orientation == 'right':
            rotation = np.array([
                [math.cos(-angle_rad), -math.sin(-angle_rad)],
                [math.sin(-angle_rad), math.cos(-angle_rad)]
            ])
        else:
            rotation = np.array([
                [math.cos(angle_rad), -math.sin(angle_rad)],
                [math.sin(angle_rad), math.cos(angle_rad)]
            ])
        bc_prime_unit = rotation @ ab_prime_unit
    else:
        if abs(ab_prime_unit[0]) < 0.9:
            arbitrary = np.array([1, 0, 0])
        else:
            arbitrary = np.array([0, 1, 0])
        
        perpendicular = np.cross(ab_prime_unit, arbitrary)
        perpendicular = perpendicular / np.linalg.norm(perpendicular)
        
        second_axis = np.cross(perpendicular, ab_prime_unit)
        second_axis = second_axis / np.linalg.norm(second_axis)
        
        angle_rad = math.radians(angle_deg)
        if orientation == 'right':
            angle_rad = -angle_rad
        
        bc_prime_unit = (math.cos(angle_rad) * ab_prime_unit + 
                         math.sin(angle_rad) * second_axis)
    
    bc_prime = bc_prime_unit * magnitude_bc
    c_prime = b_prime + bc_prime
    
    return c_prime

# Backwards compatibility alias
calcular_punto_c = compute_third_point


def main():
    print("=== Equiangular Triangle Point Calculator ===")
    
    print("\n2D Example:")
    a = np.array([0, 0])
    b = np.array([3, 0])
    c = np.array([4, 2])
    
    angle, magnitude, is_2d = compute_angle_and_magnitude(a, b, c)
    print(f"Original Angle: {angle:.2f}°")
    print(f"BC Segment Magnitude: {magnitude:.4f}")
    
    a_prime = np.array([1, 1])
    b_prime = np.array([5, 2])
    
    c_prime = compute_third_point(a_prime, b_prime, angle, magnitude, is_2d)
    print(f"Computed c': {c_prime}")
    
    print("\n3D Example:")
    a_3d = np.array([0, 0, 0])
    b_3d = np.array([2, 0, 0])
    c_3d = np.array([3, 1, 1])
    
    angle_3d, mag_3d, _ = compute_angle_and_magnitude(a_3d, b_3d, c_3d)
    a_prime_3d = np.array([0, 0, 0])
    b_prime_3d = np.array([1, 1, 1])
    
    c_prime_3d = compute_third_point(a_prime_3d, b_prime_3d, angle_3d, mag_3d, is_2d=False)
    print(f"Computed 3D c': {c_prime_3d}")

if __name__ == "__main__":
    main()
