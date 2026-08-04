import numpy as np
import math

def calcular_angulo_y_magnitud(a, b, c):
    """
    Calcula el ángulo entre vectores AB y BC, y la magnitud del vector BC.
    
    Args:
        a, b, c: Puntos originales (tuplas o listas de [x, y] o [x, y, z])
    
    Returns:
        angulo: Ángulo en grados entre los vectores
        magnitud_bc: Longitud del vector BC
        es_2d: Booleano indicando si es 2D o 3D
    """
    # Convertir a arrays numpy
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    
    # Crear vectores
    ab = b - a
    bc = c - b
    
    # Calcular magnitud de BC
    magnitud_bc = np.linalg.norm(bc)
    
    # Calcular ángulo entre vectores
    # Producto punto
    dot_product = np.dot(ab, bc)
    
    # Magnitudes
    mag_ab = np.linalg.norm(ab)
    mag_bc = np.linalg.norm(bc)
    
    # Ángulo en radianes
    cos_angulo = dot_product / (mag_ab * mag_bc)
    # Para evitar errores numéricos
    cos_angulo = np.clip(cos_angulo, -1.0, 1.0)
    angulo_rad = np.arccos(cos_angulo)
    
    # Ángulo en grados
    angulo_grados = np.degrees(angulo_rad)
    
    # Determinar si es 2D o 3D
    es_2d = len(a) == 2
    
    return angulo_grados, magnitud_bc, es_2d

def calcular_punto_c(a_prima, b_prima, angulo, magnitud_bc, es_2d=True, orientacion='auto'):
    """
    Calcula el punto c' que forma el mismo ángulo con a'b' y la misma magnitud que BC.
    
    Args:
        a_prima, b_prima: Puntos que definen el vector base (tuplas o listas)
        angulo: Ángulo en grados a mantener
        magnitud_bc: Magnitud del vector original BC
        es_2d: True si es 2D, False si es 3D
        orientacion: 'auto', 'left', o 'right' - define a qué lado del vector AB se coloca C
    
    Returns:
        c_prima: Punto calculado
    """
    # Convertir a arrays numpy
    a_prima = np.array(a_prima)
    b_prima = np.array(b_prima)
    
    # Vector base
    ab_prima = b_prima - a_prima
    
    # Normalizar vector base
    mag_ab_prima = np.linalg.norm(ab_prima)
    if mag_ab_prima < 1e-10:
        raise ValueError("El vector a'b' tiene magnitud cero")
    
    ab_prima_unit = ab_prima / mag_ab_prima
    
    # Crear vector perpendicular (en 2D) o un vector en el plano (en 3D)
    if es_2d:
        # En 2D, la rotación es simple
        angulo_rad = math.radians(angulo)
        
        # Vector rotado para BC'
        # Si se especifica orientación, ajustamos el signo
        if orientacion == 'right':
            # Rotación en sentido horario
            rotacion = np.array([
                [math.cos(-angulo_rad), -math.sin(-angulo_rad)],
                [math.sin(-angulo_rad), math.cos(-angulo_rad)]
            ])
        else:
            # Rotación en sentido antihorario (default)
            rotacion = np.array([
                [math.cos(angulo_rad), -math.sin(angulo_rad)],
                [math.sin(angulo_rad), math.cos(angulo_rad)]
            ])
        
        # Aplicar rotación al vector base
        bc_prima_unit = rotacion @ ab_prima_unit
        
    else:
        # En 3D, necesitamos un vector perpendicular al plano definido por AB y un vector arbitrario
        # Para simplificar, creamos un vector perpendicular a AB
        # Primero, crear un vector que no sea paralelo a AB
        if abs(ab_prima_unit[0]) < 0.9:
            arbitrary = np.array([1, 0, 0])
        else:
            arbitrary = np.array([0, 1, 0])
        
        # Vector perpendicular a AB (en el plano)
        perpendicular = np.cross(ab_prima_unit, arbitrary)
        perpendicular = perpendicular / np.linalg.norm(perpendicular)
        
        # Vector perpendicular en el plano ortogonal (segundo eje en el plano de rotación)
        segundo_eje = np.cross(perpendicular, ab_prima_unit)
        segundo_eje = segundo_eje / np.linalg.norm(segundo_eje)
        
        # Rotación en el plano definido por ab_prima_unit y segundo_eje
        angulo_rad = math.radians(angulo)
        
        # Si orientación es right, invertimos el ángulo
        if orientacion == 'right':
            angulo_rad = -angulo_rad
        
        # Vector rotado
        bc_prima_unit = (math.cos(angulo_rad) * ab_prima_unit + 
                        math.sin(angulo_rad) * segundo_eje)
    
    # Calcular vector BC' con la magnitud original
    bc_prima = bc_prima_unit * magnitud_bc
    
    # Calcular c' = b' + bc'
    c_prima = b_prima + bc_prima
    
    return c_prima

def main():
    """
    Función principal para demostrar el uso del script.
    """
    print("=== Calculador de ángulos en Python ===")
    print()
    
    # Ejemplo de uso
    print("Ejemplo en 2D:")
    # Puntos originales
    a = np.array([0, 0])
    b = np.array([3, 0])
    c = np.array([4, 2])
    
    print(f"Puntos originales:")
    print(f"  a = {a}")
    print(f"  b = {b}")
    print(f"  c = {c}")
    
    # Calcular ángulo y magnitud originales
    angulo, magnitud, es_2d = calcular_angulo_y_magnitud(a, b, c)
    print(f"\nÁngulo original: {angulo:.2f}°")
    print(f"Magnitud BC: {magnitud:.4f}")
    
    # Nuevos puntos a' y b'
    a_prima = np.array([1, 1])
    b_prima = np.array([5, 2])
    
    print(f"\nNuevos puntos:")
    print(f"  a' = {a_prima}")
    print(f"  b' = {b_prima}")
    
    # Calcular c'
    c_prima = calcular_punto_c(a_prima, b_prima, angulo, magnitud, es_2d)
    print(f"\nc' calculado: {c_prima}")
    
    # Verificar
    vector_a_prima_b_prima = b_prima - a_prima
    vector_b_prima_c_prima = c_prima - b_prima
    
    # Calcular ángulo resultante
    dot = np.dot(vector_a_prima_b_prima, vector_b_prima_c_prima)
    mag1 = np.linalg.norm(vector_a_prima_b_prima)
    mag2 = np.linalg.norm(vector_b_prima_c_prima)
    angulo_resultado = np.degrees(np.arccos(np.clip(dot/(mag1*mag2), -1, 1)))
    
    print(f"\nVerificación:")
    print(f"  Vector a'b': {vector_a_prima_b_prima}")
    print(f"  Vector b'c': {vector_b_prima_c_prima}")
    print(f"  Ángulo resultante: {angulo_resultado:.2f}°")
    print(f"  Magnitud b'c': {mag2:.4f} (Original: {magnitud:.4f})")
    
    # Ejemplo 3D
    print("\n" + "="*50)
    print("\nEjemplo en 3D:")
    
    a_3d = np.array([0, 0, 0])
    b_3d = np.array([2, 0, 0])
    c_3d = np.array([3, 1, 1])
    
    angulo_3d, magnitud_3d, _ = calcular_angulo_y_magnitud(a_3d, b_3d, c_3d)
    
    a_prima_3d = np.array([0, 0, 0])
    b_prima_3d = np.array([1, 1, 1])
    
    c_prima_3d = calcular_punto_c(a_prima_3d, b_prima_3d, angulo_3d, magnitud_3d, es_2d=False)
    
    print(f"Puntos 3D originales: a={a_3d}, b={b_3d}, c={c_3d}")
    print(f"Ángulo: {angulo_3d:.2f}°")
    print(f"Nuevos puntos: a'={a_prima_3d}, b'={b_prima_3d}")
    print(f"c' calculado: {c_prima_3d}")

def calcular_interactivo():
    """
    Función interactiva para ingresar puntos manualmente.
    """
    print("\n=== Modo Interactivo ===")
    
    dimension = input("¿2D o 3D? (2/3): ").strip()
    es_2d = dimension == "2"
    
    if es_2d:
        print("\nIngrese puntos originales (x, y):")
        a_x = float(input("a.x: "))
        a_y = float(input("a.y: "))
        b_x = float(input("b.x: "))
        b_y = float(input("b.y: "))
        c_x = float(input("c.x: "))
        c_y = float(input("c.y: "))
        
        a = np.array([a_x, a_y])
        b = np.array([b_x, b_y])
        c = np.array([c_x, c_y])
        
        print("\nIngrese nuevos puntos a' y b' (x, y):")
        ap_x = float(input("a'.x: "))
        ap_y = float(input("a'.y: "))
        bp_x = float(input("b'.x: "))
        bp_y = float(input("b'.y: "))
        
        a_prima = np.array([ap_x, ap_y])
        b_prima = np.array([bp_x, bp_y])
    else:
        print("\nIngrese puntos originales (x, y, z):")
        a_x = float(input("a.x: "))
        a_y = float(input("a.y: "))
        a_z = float(input("a.z: "))
        b_x = float(input("b.x: "))
        b_y = float(input("b.y: "))
        b_z = float(input("b.z: "))
        c_x = float(input("c.x: "))
        c_y = float(input("c.y: "))
        c_z = float(input("c.z: "))
        
        a = np.array([a_x, a_y, a_z])
        b = np.array([b_x, b_y, b_z])
        c = np.array([c_x, c_y, c_z])
        
        print("\nIngrese nuevos puntos a' y b' (x, y, z):")
        ap_x = float(input("a'.x: "))
        ap_y = float(input("a'.y: "))
        ap_z = float(input("a'.z: "))
        bp_x = float(input("b'.x: "))
        bp_y = float(input("b'.y: "))
        bp_z = float(input("b'.z: "))
        
        a_prima = np.array([ap_x, ap_y, ap_z])
        b_prima = np.array([bp_x, bp_y, bp_z])
    
    # Calcular ángulo original
    angulo, magnitud, _ = calcular_angulo_y_magnitud(a, b, c)
    
    print(f"\nÁngulo original: {angulo:.2f}°")
    print(f"Magnitud BC: {magnitud:.4f}")
    
    # Calcular c'
    orientacion = input("\n¿Orientación? (auto/left/right): ").strip().lower()
    c_prima = calcular_punto_c(a_prima, b_prima, angulo, magnitud, es_2d, orientacion)
    
    print(f"\n¡c' = {c_prima}!")
    
    # Verificar
    vector_base = b_prima - a_prima
    vector_nuevo = c_prima - b_prima
    dot = np.dot(vector_base, vector_nuevo)
    mag_base = np.linalg.norm(vector_base)
    mag_nuevo = np.linalg.norm(vector_nuevo)
    angulo_resultado = np.degrees(np.arccos(np.clip(dot/(mag_base*mag_nuevo), -1, 1)))
    
    print(f"\nVerificación:")
    print(f"  Ángulo resultante: {angulo_resultado:.2f}°")
    print(f"  Magnitud b'c': {mag_nuevo:.4f} (original: {magnitud:.4f})")

if __name__ == "__main__":
    main()
    respuesta = input("\n¿Desea usar el modo interactivo? (s/n): ").strip().lower()
    if respuesta == 's':
        calcular_interactivo()