import urllib.request
import os
import sys

# URLs públicas y estables del dataset oficial NSL-KDD en GitHub
# URLs públicas y estables del dataset oficial NSL-KDD en GitHub (repositorio jmnwong/NSL-KDD-Dataset)
TRAIN_URL = "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTrain%2B.txt"
TEST_URL = "https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTest%2B.txt"

# Rutas de salida en la raíz del proyecto
current_dir = os.path.dirname(os.path.abspath(__file__))
workspace_dir = os.path.dirname(current_dir)

train_dest = os.path.join(workspace_dir, "kdd_train.csv")
test_dest = os.path.join(workspace_dir, "kdd_test.csv")

def download_file(url, destination):
    print(f"Descargando: {url}")
    print(f"Destino:     {destination}")
    
    def report_progress(block_num, block_size, total_size):
        read_so_far = block_num * block_size
        if total_size > 0:
            percent = min(100.0, (read_so_far * 100.0) / total_size)
            sys.stdout.write(f"\rProgreso: {percent:.2f}% ({read_so_far / (1024*1024):.2f} MB / {total_size / (1024*1024):.2f} MB)")
        else:
            sys.stdout.write(f"\rDescargados: {read_so_far / (1024*1024):.2f} MB")
        sys.stdout.flush()

    try:
        urllib.request.urlretrieve(url, destination, report_progress)
        print("\nDescarga completada con éxito.\n")
    except Exception as e:
        print(f"\nError al descargar el archivo: {e}")
        sys.exit(1)

if __name__ == "__main__":
    print("=== Iniciando Descarga del Dataset NSL-KDD Real ===")
    
    # Descargar dataset de entrenamiento
    if not os.path.exists(train_dest):
        download_file(TRAIN_URL, train_dest)
    else:
        print(f"El dataset de entrenamiento ya existe: {train_dest}")

    # Descargar dataset de prueba/validación
    if not os.path.exists(test_dest):
        download_file(TEST_URL, test_dest)
    else:
        print(f"El dataset de prueba ya existe: {test_dest}")

    print("Proceso finalizado correctamente. Los datasets están listos.")
