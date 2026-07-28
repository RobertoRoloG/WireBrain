#include "../include/Matrix.h"
#include <stdexcept>
#include <iomanip>

Matrix::Matrix(int r, int c) : rows(r), cols(c), data(r * c, 0.0) {}

double& Matrix::at(int r, int c) {
    // Para máximo rendimiento en IoT/Edge, evitamos comprobaciones de límites en producción.
    return data[r * cols + c];
}

double Matrix::at(int r, int c) const {
    return data[r * cols + c];
}

void Matrix::randomize() {
    // Inicialización de pesos. En redes neuronales es común usar una distribución uniforme o normal.
    // Usaremos un generador de calidad como std::mt19937 y distribución uniforme en [-1.0, 1.0].
    std::random_device rd;
    std::mt19937 gen(rd());
    // Xavier/Glorot initialization suele ser mejor, pero como primer paso usaremos uniforme simple en [-1.0, 1.0].
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    for (double& val : data) {
        val = dist(gen);
    }
}

void Matrix::add(const Matrix& m) {
    if (rows != m.rows || cols != m.cols) {
        throw std::invalid_argument("Dimension mismatch for matrix addition.");
    }
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] += m.data[i];
    }
}

Matrix Matrix::multiply(const Matrix& a, const Matrix& b) {
    if (a.cols != b.rows) {
        throw std::invalid_argument("Dimension mismatch for matrix multiplication.");
    }

    Matrix result(a.rows, b.cols);

    // Optimización de acceso a caché: Bucle ikj en lugar del tradicional ijk.
    // Esto garantiza que el acceso a b.data[k * b.cols + j] y result.data[i * result.cols + j] 
    // en el bucle interno 'j' sea secuencial (stride-1), aprovechando la localidad espacial
    // y reduciendo drásticamente los fallos de caché (L1/L2 cache misses).
    for (int i = 0; i < a.rows; ++i) {
        int i_a_cols = i * a.cols;
        int i_res_cols = i * result.cols;
        for (int k = 0; k < a.cols; ++k) {
            double r = a.data[i_a_cols + k];
            int k_b_cols = k * b.cols;
            for (int j = 0; j < b.cols; ++j) {
                result.data[i_res_cols + j] += r * b.data[k_b_cols + j];
            }
        }
    }

    return result;
}

void Matrix::map(double (*func)(double)) {
    for (double& val : data) {
        val = func(val);
    }
}

void Matrix::print() {
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            std::cout << std::setw(8) << std::fixed << std::setprecision(4) << at(i, j) << " ";
        }
        std::cout << "\n";
    }
    std::cout << std::endl;
}
