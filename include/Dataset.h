#ifndef DATASET_H
#define DATASET_H

#include "Matrix.h"
#include <vector>
#include <string>
#include <unordered_map>

struct Dataset {
    std::vector<Matrix> inputs;
    std::vector<Matrix> targets;
    
    void shuffle(); // Mezclar muestras para SGD
};

class DatasetParser {
private:
    // Mapeos para codificar las columnas categóricas
    std::unordered_map<std::string, int> protocol_map;
    std::unordered_map<std::string, int> service_map;
    std::unordered_map<std::string, int> flag_map;

    // Vectores para Min-Max Normalización
    std::vector<double> min_vals;
    std::vector<double> max_vals;

    bool is_fit = false; // Indica si ya se calcularon las estadísticas de entrenamiento

    int get_or_create_category(const std::string& val, std::unordered_map<std::string, int>& map);

public:
    DatasetParser();
    Dataset parse(const std::string& filepath, bool fit_normalization = true, int limit = -1);
    Matrix parse_single_line(const std::string& line);
};

#endif
