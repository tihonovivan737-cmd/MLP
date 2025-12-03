import matplotlib.pyplot as plt
import re
import pandas as pd


def read_data_pre(file_path):
    predicted_classes = []
    actual_classes = []

    with open(file_path, 'r') as file:
        for line in file:
            match = re.match(r'\d+\): Predicted class = (\d+), Actual class = (\d+)', line)
            if match:
                predicted = int(match.group(1))
                actual = int(match.group(2))

                predicted_classes.append(predicted)
                actual_classes.append(actual)

    return predicted_classes, actual_classes


def read_data_err(file_path):
    epochs = []
    errors = []
    accuracies = []

    with open(file_path, 'r') as file:
        for line in file:
            match = re.match(r'Epoch (\d+): Error = ([\d.]+), Accuracy = ([\d.]+)%', line)
            if match:
                epoch = int(match.group(1))
                error = float(match.group(2))
                accuracy = float(match.group(3))

                epochs.append(epoch)
                errors.append(error)
                accuracies.append(accuracy)

    return epochs, errors, accuracies


def plot_error(epochs, errors,name):
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, errors, label='Error', color='b')
    plt.xlabel('Epoch')
    plt.ylabel('Error')
    plt.title(name)
    plt.legend()
    plt.grid()
    plt.show()


def plot_accuracy(epochs, accuracies,name):
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, accuracies, label='Accuracy', color='g')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title(name)
    plt.legend()
    plt.grid()
    plt.show()


def create_dataframe(predicted_classes, actual_classes):
    data = {
        "Predicted Class": predicted_classes,
        "Actual Class": actual_classes
    }
    df = pd.DataFrame(data)
    return df


def highlight_mismatches(s):
    return ['background-color: red' if s['Predicted Class'] != s['Actual Class'] else '' for _ in s]


def main():
    # File paths
    file_path_predictions = 'predictions.txt'
    file_path_errors = 'error_accuracy.txt'
    file_path_predictions_test = 'predictions_test.txt'
    file_path_errors_test = 'error_accuracy_test.txt'

    predicted_classes, actual_classes = read_data_pre(file_path_predictions)
    df = create_dataframe(predicted_classes, actual_classes)
    df_styled = df.style.apply(highlight_mismatches, axis=1)
    df_styled = df_styled.set_table_styles([{'selector': 'td', 'props': [('padding', '40px')]}])
    excel_file = 'predicted_vs_actual_classes.xlsx'
    df_styled.to_excel(excel_file, index=False, engine='openpyxl')

    predicted_classes, actual_classes = read_data_pre(file_path_predictions_test)
    df2 = create_dataframe(predicted_classes, actual_classes)
    df_styled2 = df2.style.apply(highlight_mismatches, axis=1)
    df_styled2 = df_styled2.set_table_styles([{'selector': 'td', 'props': [('padding', '40px')]}])
    excel_file2 = 'predicted_vs_actual_classes_test.xlsx'
    df_styled2.to_excel(excel_file2, index=False, engine='openpyxl')

    epochs, errors, accuracies = read_data_err(file_path_errors)
    name1 = 'train'
    plot_error(epochs, errors, name1)
    plot_accuracy(epochs, accuracies,name1)

    epochs_test, errors_test, accuracies_test = read_data_err(file_path_errors_test)
    name2 = 'test'
    plot_error(epochs_test, errors_test, name2)
    plot_accuracy(epochs_test, accuracies_test, name2)


if __name__ == '__main__':
    main()
