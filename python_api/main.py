import ctypes
import os
import sys

# Determinar la ruta de la DLL en base a la ubicación del script
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
dll_path = os.path.join(parent_dir, "wirebrain.dll")

if not os.path.exists(dll_path):
    # Si no se encuentra en el directorio padre, buscar en el de trabajo actual
    dll_path = os.path.abspath("wirebrain.dll")

print(f"Cargando biblioteca dinamica desde: {dll_path}")

try:
    # Cargar la DLL
    lib = ctypes.CDLL(dll_path)
except Exception as e:
    print(f"Error critico al cargar la DLL: {e}")
    sys.exit(1)

# Configurar tipos de datos para la interfaz C
# NeuralNetwork* create_network(const int* topology, int topology_size)
lib.create_network.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
lib.create_network.restype = ctypes.c_void_p

# void destroy_network(NeuralNetwork* net)
lib.destroy_network.argtypes = [ctypes.c_void_p]
lib.destroy_network.restype = None

# void train_network(NeuralNetwork* net, const double* input_data, const double* target_data, double learning_rate, double momentum)
lib.train_network.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_double,
    ctypes.c_double
]
lib.train_network.restype = None

# void predict_network(NeuralNetwork* net, const double* input_data, double* output_data)
lib.predict_network.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double)
]
lib.predict_network.restype = None

# void evaluate_network(NeuralNetwork* net, const double* inputs_flat, const double* targets_flat, int num_samples, double* metrics_out)
lib.evaluate_network.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_double)
]
lib.evaluate_network.restype = None

# bool save_network_binary(NeuralNetwork* net, const char* filepath)
lib.save_network_binary.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
lib.save_network_binary.restype = ctypes.c_bool

# bool load_network_binary(NeuralNetwork* net, const char* filepath)
lib.load_network_binary.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
lib.load_network_binary.restype = ctypes.c_bool

# bool save_network_json(NeuralNetwork* net, const char* filepath)
lib.save_network_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
lib.save_network_json.restype = ctypes.c_bool

# 1. Definir topologia de red profunda para NIDS [41, 32, 16, 1]
topology_data = [41, 32, 16, 1]
topology_array = (ctypes.c_int * len(topology_data))(*topology_data)

print("Inicializando NeuralNetwork C++ (41 -> 32 -> 16 -> 1) a traves de ctypes...")
net_ptr = lib.create_network(topology_array, len(topology_data))

if not net_ptr:
    print("Error: No se pudo obtener el puntero de la red neuronal.")
    sys.exit(1)

print(f"Red neuronal creada en C++ con exito. Direccion del puntero: {hex(net_ptr)}")

# 2. Crear datos de prueba para la inferencia (41 inputs normalizados)
# Generamos un vector de características simuladas de red en el rango [0, 1]
input_features = [0.05 * (i % 20) for i in range(41)]
input_array = (ctypes.c_double * 41)(*input_features)

# Reservar buffer para la prediccion de salida (1 neurona de salida)
output_buffer = (ctypes.c_double * 1)(0.0)

# 3. Prediccion inicial (antes de entrenar)
print("\n--- Ejecutando predict_network (Inferencia Inicial) ---")
lib.predict_network(net_ptr, input_array, output_buffer)
initial_prediction = output_buffer[0]
print(f"Prediccion inicial: {initial_prediction:.8f}")

# 4. Entrenamiento de una iteracion (ajustando la salida a 1.0 - Intrusión/Ataque)
target_values = [1.0]
target_array = (ctypes.c_double * 1)(*target_values)
lr = 0.5

momentum = 0.9
print(f"\n--- Ejecutando train_network (Ajustando salida a {target_values[0]}) ---")
print(f"Learning rate: {lr} | Momentum: {momentum}")
lib.train_network(net_ptr, input_array, target_array, lr, momentum)

# 5. Validar prediccion tras el paso de entrenamiento
print("\n--- Ejecutando predict_network (Inferencia Post-Entrenamiento) ---")
lib.predict_network(net_ptr, input_array, output_buffer)
post_prediction = output_buffer[0]
print(f"Prediccion final: {post_prediction:.8f}")
print(f"Cambio neto en la prediccion: {post_prediction - initial_prediction:+.8f}")

# 6. Evaluar la red con un lote simulado de 3 muestras
print("\n--- Ejecutando evaluate_network (Evaluacion por Lotes desde Python) ---")
test_inputs = []
for i in range(3):
    test_inputs.extend([0.1 * ((i + j) % 10) for j in range(41)])

test_targets = [1.0, 0.0, 1.0]

inputs_flat_array = (ctypes.c_double * len(test_inputs))(*test_inputs)
targets_flat_array = (ctypes.c_double * len(test_targets))(*test_targets)
metrics_buffer = (ctypes.c_double * 4)(0.0)

lib.evaluate_network(
    net_ptr,
    inputs_flat_array,
    targets_flat_array,
    len(test_targets),
    metrics_buffer
)

print("Metricas de Clasificacion calculadas en C++ y recibidas en Python:")
print(f"Accuracy (Exactitud):  {metrics_buffer[0]*100.0:.2f} %")
print(f"Precision (Precision): {metrics_buffer[1]*100.0:.2f} %")
print(f"Recall (Sensibilidad): {metrics_buffer[2]*100.0:.2f} %")
print(f"F1-Score:              {metrics_buffer[3]*100.0:.2f} %")

# 7. Guardar modelo entrenado en Binario y JSON
bin_path = os.path.join(parent_dir, "model_weights.bin").encode('utf-8')
json_path = os.path.join(parent_dir, "model_weights.json").encode('utf-8')

print("\n--- Guardando modelo en disco (Persistencia Dual) ---")
success_bin = lib.save_network_binary(net_ptr, bin_path)
success_json = lib.save_network_json(net_ptr, json_path)

print(f"Guardado Binario (.bin): {'OK' if success_bin else 'ERROR'}")
print(f"Guardado JSON (.json):    {'OK' if success_json else 'ERROR'}")

# 8. Validar carga del modelo en una nueva red neuronal
print("\n--- Cargando pesos en una nueva red neuronal para validacion ---")
net_val_ptr = lib.create_network(topology_array, len(topology_data))
success_load = lib.load_network_binary(net_val_ptr, bin_path)

if success_load:
    print("Nueva red cargada con exito desde el archivo binario.")
    # Realizar inferencia en la nueva red
    output_val_buffer = (ctypes.c_double * 1)(0.0)
    lib.predict_network(net_val_ptr, input_array, output_val_buffer)
    loaded_prediction = output_val_buffer[0]
    print(f"Prediccion de la red cargada:  {loaded_prediction:.8f}")
    print(f"Prediccion de la red original: {post_prediction:.8f}")
    diff = abs(loaded_prediction - post_prediction)
    print(f"Diferencia matematica:         {diff:.8f}")
    if diff < 1e-9:
        print(">>> VERIFICACION EXITOSA: Los pesos restaurados son 100% identicos.")
    else:
        print(">>> VERIFICACION FALLIDA: Las predicciones difieren.")
else:
    print("Error al cargar la nueva red.")

# Liberar memoria de la red de validacion
lib.destroy_network(net_val_ptr)

# 9. Liberar la memoria del heap en C++
print("\nDestruyendo red neuronal original y liberando memoria en C++...")
lib.destroy_network(net_ptr)
print("Prueba completada satisfactoriamente.")
