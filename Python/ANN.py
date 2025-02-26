import matplotlib.pyplot as plt
import numpy as np

def draw_neural_network(input_neurons, hidden_neurons1, hidden_neurons2, output_neurons):
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('off')
    
    # Define the positions of the neurons
    input_layer = np.linspace(0.1, 0.9, input_neurons)
    hidden_layer1 = np.linspace(0.1, 0.9, hidden_neurons1)
    hidden_layer2 = np.linspace(0.1, 0.9, hidden_neurons2)
    output_layer = np.linspace(0.4, 0.6, output_neurons)
    
    # Draw neurons
    for i in input_layer:
        ax.add_patch(plt.Circle((0.1, i), 0.03, color='green'))
    for i in hidden_layer1[:4]:  # Drawing the first 4 neurons in hidden layer 1
        ax.add_patch(plt.Circle((0.3, i), 0.03, color='blue'))
    ax.text(0.3, 0.5, '...', horizontalalignment='center', verticalalignment='center')
    for i in hidden_layer2[:4]:  # Drawing the first 4 neurons in hidden layer 2
        ax.add_patch(plt.Circle((0.5, i), 0.03, color='blue'))
    ax.text(0.5, 0.5, '...', horizontalalignment='center', verticalalignment='center')
    for i in output_layer:
        ax.add_patch(plt.Circle((0.9, i), 0.03, color='red'))
    
    # Draw connections
    for i in input_layer:
        for j in hidden_layer1[:4]:  # Connect input layer to the first 4 neurons in hidden layer 1
            ax.plot([0.1, 0.3], [i, j], 'k-')
    for i in hidden_layer1[:4]:  # Connect first 4 neurons in hidden layer 1 to the first 4 neurons in hidden layer 2
        for j in hidden_layer2[:4]:
            ax.plot([0.3, 0.5], [i, j], 'k-')
    for i in hidden_layer2[:4]:  # Connect first 4 neurons in hidden layer 2 to the output layer
        for j in output_layer:
            ax.plot([0.5, 0.9], [i, j], 'k-')
    
    plt.show()

# Example usage
draw_neural_network(4, 64, 64, 2)
