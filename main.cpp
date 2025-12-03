#include <iostream>
#include <fstream>
#include <cmath>
#include <random>
#include <sstream>

using namespace std;

double sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}

double sigmoid_derivative(double x) {
    return x * (1.0 - x);
}

int maxx(double* y, int sizee) {
    int max_i = 0;
    double max_val = y[0];
    for (int i = 1; i < sizee; ++i) {
        if (y[i] > max_val) {
            max_val = y[i];
            max_i = i;
        }
    }
    return max_i;
}

void passage_forward(double*** w, double** u, double** s, double** y, double** b, double** d, double** ep, double** delta, int* size1, int inputs, int layers, int p) {
    for (int k = 0; k < layers + 1; ++k) {
        for (int j = 0; j < size1[k + 1]; ++j) {
            s[k][j] = 0;
            for (int i = 0; i < size1[k]; ++i) {
                if (k == 0) {
                    s[k][j] += w[k][i][j] * u[p][i] + b[k][j];
                } else {
                    s[k][j] += w[k][i][j] * y[k - 1][i] + b[k][j];
                }
            }
            y[k][j] = sigmoid(s[k][j]);
        }
    }

    double sum = 0;
    for (int i = 0; i < size1[layers + 1]; ++i) {
        sum += exp(s[layers][i]);
    }
    for (int i = 0; i < size1[layers + 1]; ++i) {
        y[layers][i] = exp(s[layers][i]) / sum;
    }

    for (int j = 0; j < size1[layers + 1]; ++j) {
        ep[layers][j] = d[p][j] - y[layers][j];
        delta[layers][j] = ep[layers][j];
    }
}


void passage_back(double*** w, double** u, double** s, double** y, double** b, double** d, double** ep, double** delta, double*** wg, double** bg, int* size1, int inputs, int layers, int m) {
    for (int k = layers - 1; k >= 0; --k) {
        for (int j = 0; j < size1[k + 1]; ++j) {
            ep[k][j] = 0;
            for (int i = 0; i < size1[k + 2]; ++i) {
                ep[k][j] += w[k + 1][j][i] * delta[k + 1][i];
            }
            delta[k][j] = ep[k][j] * sigmoid_derivative(y[k][j]);
        }
    }

    for (int k = 0; k < layers + 1; ++k) {
        for (int i = 0; i < size1[k]; ++i) {
            for (int j = 0; j < size1[k + 1]; ++j) {
                if (k == 0) {
                    wg[k][i][j] += u[m][i] * delta[k][j];
                } else {
                    wg[k][i][j] += y[k - 1][i] * delta[k][j];
                }
            }
        }

        for (int j = 0; j < size1[k + 1]; ++j) {
            bg[k][j] += delta[k][j];
        }
    }
}

int main() {

    setlocale(LC_ALL, "Russian");
    ifstream file("train.txt");
    ifstream file_test("test.txt");
    int N =100;
    int N_test = 50;
    int inputs = 4;
    int outputs = 3;
    double learning_rate;
    int epochs;
    double b_val;
    double** u = new double*[N];
    double** d = new double*[N];
    double** u_test = new double*[N_test];
    double** d_test = new double*[N_test];

    for (int i = 0; i < N; ++i) {
        u[i] = new double[inputs];
        d[i] = new double[outputs];
    }

    for (int i = 0; i < N_test; ++i) {
        u_test[i] = new double[inputs];
        d_test[i] = new double[outputs];
    }

    string line;
    int i = 0;
    while (getline(file, line)) {
    stringstream s(line);
    for (int j = 0; j < inputs; ++j) {
        s >> u[i][j];
    }
    int class_label;
    s >> class_label;
    for (int j = 0; j < outputs; ++j) {
        if (j == class_label) {
            d[i][j] = 1.0;
        } else {
            d[i][j] = 0.0;
        }
    }
    i++;
    }
    file.close();

//Тестовая
    string line_test;
    int m = 0;
    while (getline(file_test, line_test)) {
    stringstream s_test(line_test);
    for (int j = 0; j < inputs; ++j) {
        s_test >>  u_test[m][j];
    }
    int class_label_test;
    s_test >> class_label_test;
    for (int j = 0; j < outputs; ++j) {
        if (j == class_label_test) {
            d_test[m][j] = 1.0;
        } else {
            d_test[m][j] = 0.0;
        }
    }
    m++;
    }
    file.close();



    int layers;
    cout << "Введите количество слоев: ";
    cin >> layers;

    int* size1 = new int[layers + 2];
    size1[0] = inputs;
    for (int i = 0; i < layers; ++i) {
        cout << "Введите количество нейронов в слое " << i + 1 << ": ";
        cin >> size1[i + 1];
    }
    size1[layers + 1] = outputs;
    cout << "Введите количество эпох: ";
    cin >> epochs;
    cout << "Введите коэффициент обучения: ";
    cin >> learning_rate;
    cout << "Введите значение b: ";
    cin >> b_val;
    double*** w = new double**[layers + 1];
    double*** wg = new double**[layers + 1];
    double** b = new double*[layers + 1];
    double** bg = new double*[layers + 1];

    for (int k = 0; k < layers + 1; ++k) {
        w[k] = new double*[size1[k]];
        wg[k] = new double*[size1[k]];
        b[k] = new double[size1[k + 1]];
        bg[k] = new double[size1[k + 1]];

        for (int i = 0; i < size1[k]; ++i) {
            w[k][i] = new double[size1[k + 1]];
            wg[k][i] = new double[size1[k + 1]];
        }

        for (int j = 0; j < size1[k + 1]; ++j) {
            b[k][j] = b_val;
        }
    }

    for (int k = 0; k < layers + 1; ++k) {
        for (int i = 0; i < size1[k]; ++i) {
            for (int j = 0; j < size1[k + 1]; ++j) {
                w[k][i][j] = (double)rand() / RAND_MAX * 2 - 1;;
            }
        }
    }
    double** y = new double*[layers + 1];
    double** s = new double*[layers + 1];
    double** ep = new double*[layers + 1];
    double** delta = new double*[layers + 1];

    for (int k = 0; k < layers + 1; ++k) {
        y[k] = new double[size1[k + 1]];
        s[k] = new double[size1[k + 1]];
        ep[k] = new double[size1[k + 1]];
        delta[k] = new double[size1[k + 1]];
    }
    ofstream error_accuracy_file("C:/Users/beleb/PycharmProjects/tvi1/error_accuracy.txt");
    ofstream predictions_file("C:/Users/beleb/PycharmProjects/tvi1/predictions.txt");
    ofstream predictions_file_test("C:/Users/beleb/PycharmProjects/tvi1/predictions_test.txt");
    ofstream error_accuracy_file_test("C:/Users/beleb/PycharmProjects/tvi1/error_accuracy_test.txt");
    for (int epoch = 0; epoch <= epochs; epoch++) {
        double Q = 0;
        int correct_predictions = 0;
        double Q_test = 0;
        int correct_predictions_test = 0;

        for (int k = 0; k < layers + 1; ++k) {
            for (int i = 0; i < size1[k]; ++i) {
                for (int j = 0; j < size1[k + 1]; ++j) {
                    wg[k][i][j] = 0;
                }
            }
            for (int j = 0; j < size1[k + 1]; ++j) {
                bg[k][j] = 0;
            }
        }
          for (int i = 0; i < N; ++i) {
            passage_forward(w, u, s, y, b, d, ep, delta, size1, inputs, layers, i);
            passage_back(w, u, s, y, b, d, ep, delta, wg, bg, size1, inputs, layers, i);
            Q += -log(y[layers][maxx(d[i], outputs)]);

            int predicted_class = maxx(y[layers], size1[layers + 1]);
            if (predicted_class == maxx(d[i], outputs)) {
                correct_predictions++;
            }

        }
         for (int i = 0; i < N_test; ++i) {
         passage_forward(w, u_test, s, y, b, d_test, ep, delta, size1, inputs, layers, i);
         int predicted_class = maxx(y[layers], size1[layers + 1]);
         Q_test += -log(y[layers][maxx(d_test[i], outputs)]);
         int predicted_class_test = maxx(y[layers], size1[layers + 1]);
         if (predicted_class_test == maxx(d_test[i], outputs)) {
                correct_predictions_test++;
            }
        }

        Q_test /= N_test;
        Q /= N;
        double accuracy = (double)correct_predictions / N * 100.0;
        double accuracy_test = (double)correct_predictions_test / N_test * 100.0;

        if (epoch == epochs){

            cout<<"Ошибка на тренеровачной выборке: " << Q<<". "<< "Точность на тренеровачной выборке: "<< accuracy<< "%."<< endl;
            cout<<"Ошибка на тестовой выборке: " << Q_test<<". "<< "Точность на тестовой выборке: "<< accuracy_test<< "%."<< endl;

        }
        error_accuracy_file << "Epoch " << epoch << ": Error = " << Q << ", Accuracy = " << accuracy << "%" << endl;
        error_accuracy_file_test << "Epoch " << epoch << ": Error = " << Q_test << ", Accuracy = " << accuracy_test << "%" << endl;
        for (int k = 0; k < layers + 1; ++k) {
            for (int i = 0; i < size1[k]; ++i) {
                for (int j = 0; j < size1[k + 1]; ++j) {
                    w[k][i][j] += learning_rate * wg[k][i][j];
                }
            }
            for (int j = 0; j < size1[k + 1]; ++j) {
                b[k][j] += learning_rate * bg[k][j];
            }
        }
    }

    for (int i = 0; i < N; ++i) {
    passage_forward(w, u, s, y, b, d, ep, delta, size1, inputs, layers, i);
    int predicted_class = maxx(y[layers], size1[layers + 1]);
    predictions_file <<  i+1 << "): Predicted class = " << predicted_class << ", Actual class = " << maxx(d[i], outputs) << endl;
}
    for (int i = 0; i < N_test; ++i) {
       passage_forward(w, u_test, s, y, b, d_test, ep, delta, size1, inputs, layers, i);
       int predicted_class = maxx(y[layers], size1[layers + 1]);
       predictions_file_test <<  i+1 << "): Predicted class = " << predicted_class << ", Actual class = " << maxx(d_test[i], outputs) << endl;
    }
    for (int i = 0; i < N; ++i) {
        delete[] u[i];
        delete[] d[i];
    }
    delete[] u;
    delete[] d;

     for (int i = 0; i < N_test; ++i) {
        delete[] u_test[i];
        delete[] d_test[i];
    }
    delete[] u_test;
    delete[] d_test;

    for (int k = 0; k < layers + 1; ++k) {
        for (int i = 0; i < size1[k]; ++i) {
            delete[] w[k][i];
            delete[] wg[k][i];
        }
        delete[] w[k];
        delete[] wg[k];
        delete[] b[k];
        delete[] bg[k];
    }
    delete[] w;
    delete[] wg;
    delete[] b;
    delete[] bg;

    for (int k = 0; k < layers + 1; ++k) {
        delete[] y[k];
        delete[] s[k];
        delete[] ep[k];
        delete[] delta[k];
    }
    delete[] y;
    delete[] s;
    delete[] ep;
    delete[] delta;

    delete[] size1;

    return 0;
}
