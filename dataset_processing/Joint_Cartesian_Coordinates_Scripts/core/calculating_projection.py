import numpy as np
from scipy.optimize import minimize, root
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def encontrar_punto_en_plano(a, b, d, d_prime, u, c=None):
    """
    Encuentra un punto x que cumple:
    ||x - a|| = d
    ||x - b|| = d'
    u·x = 0
    
    Si hay dos soluciones, devuelve la más cercana al punto c.
    
    Parámetros:
    a, b: puntos 3D (arrays de numpy)
    d, d_prime: distancias objetivo
    u: vector director del plano (normal al plano)
    c: punto de referencia para elegir entre dos soluciones (opcional)
    
    Retorna:
    x: punto solución
    """
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    u = np.array(u, dtype=float)
    
    # Normalizar u
    u = u / np.linalg.norm(u)
    
    # Método 1: Resolver sistema de ecuaciones directamente
    
    # Definir función para resolver numéricamente
    def sistema(vars):
        x = vars[:3]
        eq1 = np.dot(x - a, x - a) - d**2
        eq2 = np.dot(x - b, x - b) - d_prime**2
        eq3 = np.dot(u, x)
        return [eq1, eq2, eq3]
    
    # Método 2: Enfoque analítico (más preciso)
    # Encontrar la línea de intersección de dos esferas
    
    # Vector entre a y b
    ab = b - a
    dist_ab = np.linalg.norm(ab)
    
    # Verificar si las esferas se intersectan
    if dist_ab > d + d_prime or dist_ab < abs(d - d_prime):
        raise ValueError("Las esferas no se intersectan: distancias incompatibles")
    
    # Punto en la línea a-b a distancia h de a hacia el punto de intersección
    h = (d**2 - d_prime**2 + dist_ab**2) / (2 * dist_ab)
    
    # Punto en la línea que es el centro del círculo de intersección
    centro = a + (h / dist_ab) * ab
    
    # Radio del círculo de intersección
    radio = np.sqrt(d**2 - h**2)
    
    # Encontrar un vector perpendicular a u y al plano del círculo
    # El plano del círculo es perpendicular a ab
    
    # Elegir una base ortonormal para el círculo
    if abs(np.dot(ab, u)) < 1e-10:
        # ab es perpendicular a u - caso simple
        # Vector perpendicular a ab y a u
        v1 = np.cross(ab, u)
        v1 = v1 / np.linalg.norm(v1)
        # Segundo vector perpendicular
        v2 = np.cross(v1, ab)
        v2 = v2 / np.linalg.norm(v2)
    else:
        # Caso general
        # Vector perpendicular a ab y u
        v1 = np.cross(ab, u)
        if np.linalg.norm(v1) < 1e-10:
            # ab es paralelo a u - cualquier perpendicular a ab sirve
            # Crear un vector perpendicular a ab
            temp = np.array([1, 0, 0]) if abs(ab[0]) < 1e-10 else np.array([0, 1, 0])
            v1 = np.cross(ab, temp)
            v1 = v1 / np.linalg.norm(v1)
            v2 = np.cross(v1, ab)
            v2 = v2 / np.linalg.norm(v2)
        else:
            v1 = v1 / np.linalg.norm(v1)
            v2 = np.cross(v1, ab)
            v2 = v2 / np.linalg.norm(v2)
    
    # Ahora el círculo está dado por: centro + radio*(cosθ*v1 + sinθ*v2)
    # Pero debemos imponer que u·x = 0
    
    # Ecuación: u·(centro + radio*(cosθ*v1 + sinθ*v2)) = 0
    # => u·centro + radio*(cosθ*(u·v1) + sinθ*(u·v2)) = 0
    
    u_centro = np.dot(u, centro)
    u_v1 = np.dot(u, v1)
    u_v2 = np.dot(u, v2)
    
    # Verificar si hay solución
    if abs(radio) < 1e-10:
        # Caso degenerado: el círculo es un punto
        if abs(u_centro) < 1e-10:
            return centro
        else:
            raise ValueError("No hay solución")
    
    # Ecuación: radio*(u_v1*cosθ + u_v2*sinθ) = -u_centro
    
    # Normalizar
    norm_coeff = np.sqrt(u_v1**2 + u_v2**2)
    
    if norm_coeff < 1e-10:
        # El plano es paralelo al plano del círculo
        if abs(u_centro) < 1e-10:
            # Todo el círculo está en el plano (infinitas soluciones)
            # Elegir la más cercana a c si se proporciona
            if c is not None:
                c = np.array(c)
                # Minimizar distancia al círculo
                def distancia_a_c(theta):
                    x = centro + radio * (np.cos(theta)*v1 + np.sin(theta)*v2)
                    return np.linalg.norm(x - c)
                
                result = minimize(distancia_a_c, 0)
                theta = result.x[0]
                return centro + radio * (np.cos(theta)*v1 + np.sin(theta)*v2)
            else:
                # Devolver la primera opción (θ=0)
                return centro + radio * v1
        else:
            raise ValueError("No hay solución: el plano no intersecta al círculo")
    
    # Resolver: α cosθ + β sinθ = γ
    # donde α = u_v1, β = u_v2, γ = -u_centro/radio
    gamma = -u_centro / radio
    
    if abs(gamma) > norm_coeff + 1e-10:
        raise ValueError(f"No hay solución: |γ| = {abs(gamma)} > {norm_coeff}")
    
    # Ángulo de fase
    phi = np.arctan2(u_v2, u_v1)
    
    # Las dos soluciones
    delta = np.arccos(gamma / norm_coeff)
    theta1 = phi - delta
    theta2 = phi + delta
    
    # Las dos soluciones posibles
    x1 = centro + radio * (np.cos(theta1)*v1 + np.sin(theta1)*v2)
    x2 = centro + radio * (np.cos(theta2)*v1 + np.sin(theta2)*v2)
    
    # Verificar que ambas cumplen u·x ≈ 0
    assert abs(np.dot(u, x1)) < 1e-10
    assert abs(np.dot(u, x2)) < 1e-10
    
    # Si se proporciona c, elegir la más cercana
    if c is not None:
        c = np.array(c)
        dist1 = np.linalg.norm(x1 - c)
        dist2 = np.linalg.norm(x2 - c)
        return x1 if dist1 < dist2 else x2
    else:
        # Devolver ambas soluciones
        return x1, x2

def verificar_solucion(x, a, b, d, d_prime, u):
    """Verifica que x cumple todas las condiciones"""
    print(f"||x-a|| = {np.linalg.norm(x - a):.6f} (debe ser {d})")
    print(f"||x-b|| = {np.linalg.norm(x - b):.6f} (debe ser {d_prime})")
    print(f"u·x = {np.dot(u, x):.6f} (debe ser 0)")
    return (abs(np.linalg.norm(x - a) - d) < 1e-6 and
            abs(np.linalg.norm(x - b) - d_prime) < 1e-6 and
            abs(np.dot(u, x)) < 1e-6)

# Ejemplo de uso
if __name__ == "__main__":
    # Definir puntos y parámetros
    a = np.array([0, 0, 0])
    b = np.array([5, 0, 0])
    d = 3
    d_prime = 4
    u = np.array([0, 0, 1])  # Plano xy (z=0)
    c = np.array([1, 10, 0])  # Punto de referencia
    
    try:
        # Obtener la solución más cercana a c
        x = encontrar_punto_en_plano(a, b, d, d_prime, u, c)
        
        print(f"Solución encontrada: {x}")
        print("\nVerificación:")
        verificar_solucion(x, a, b, d, d_prime, u)
        
        # Visualizar en 3D
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Graficar puntos
        ax.scatter(*a, color='red', s=100, label='Punto a')
        ax.scatter(*b, color='blue', s=100, label='Punto b')
        ax.scatter(*x, color='green', s=100, label='Solución x')
        if c is not None:
            ax.scatter(*c, color='purple', s=100, label='Punto c')
        
        # Graficar esferas
        u_sphere = np.linspace(0, 2*np.pi, 20)
        v_sphere = np.linspace(0, np.pi, 20)
        r1 = d
        r2 = d_prime
        
        # Esfera alrededor de a
        x_sphere1 = a[0] + r1 * np.outer(np.cos(u_sphere), np.sin(v_sphere))
        y_sphere1 = a[1] + r1 * np.outer(np.sin(u_sphere), np.sin(v_sphere))
        z_sphere1 = a[2] + r1 * np.outer(np.ones_like(u_sphere), np.cos(v_sphere))
        ax.plot_surface(x_sphere1, y_sphere1, z_sphere1, alpha=0.2, color='red')
        
        # Esfera alrededor de b
        x_sphere2 = b[0] + r2 * np.outer(np.cos(u_sphere), np.sin(v_sphere))
        y_sphere2 = b[1] + r2 * np.outer(np.sin(u_sphere), np.sin(v_sphere))
        z_sphere2 = b[2] + r2 * np.outer(np.ones_like(u_sphere), np.cos(v_sphere))
        ax.plot_surface(x_sphere2, y_sphere2, z_sphere2, alpha=0.2, color='blue')
        
        # Graficar plano
        xx, yy = np.meshgrid(np.linspace(-3, 8, 10), np.linspace(-3, 8, 10))
        zz = np.zeros_like(xx)
        ax.plot_surface(xx, yy, zz, alpha=0.3, color='gray')
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.legend()
        ax.set_title('Solución del problema de intersección')
        
        plt.show()
        
    except ValueError as e:
        print(f"Error: {e}")