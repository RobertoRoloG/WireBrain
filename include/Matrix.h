#ifndef MATRIX_H
#define MATRIX_H

#include <vector>
#include <random>
#include <iostream>

class Matrix {
public:
    int rows;
    int cols;
    std::vector<double> data; 

    Matrix(int r, int c);
    double& at(int r, int c);
    double at(int r, int c) const;
    void randomize();
    void add(const Matrix& m);
    static Matrix multiply(const Matrix& a, const Matrix& b);
    void map(double (*func)(double));
    void print();
};

#endif
