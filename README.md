# UiuaIrisNet
Implementation of a 2-layer fully-connected neural network for multiclass classification of the Iris Dataset in [Uiua](https://www.uiua.org/), a tacit array programming language with no variables.  
# ...why?
Because I can :)
# How?
Since Uiua doesn't use variables in the traditional sense, it makes the process of updating weights and such rather involved. Because of limited abstraction and the language's functional nature, everything has to be designed from the ground up tailored to the specific problem. No abstract gradient evaluation or convenient backpropagation for networks of increasing size, everything must be handled manually as it currently stands. Since Uiua doesn't have variables that can be accessed in the conventional sense, we are required to use the stack to manage all of our stored data. This is also what allows for the process to be iterative. By leaving the new weights on the stack after each iteration, the next iteration can pick them up and continue the process. 
## Data Preprocessing  
After downloading a version of the Iris dataset off Kaggle, it was important that basic preprocessing was done so that the data could be learned on. After loading the CSV, its necessary to convert the text labels of the data into discrete integers. This allows for convenient onehot encoding later. Uiua makes that process easy with its ⊛ (classify) operator, classifying the data into three categories based on order of first appearance. After classifying, we shuffle our dataset randomly and remove the column headers so we can go through the training process without getting any type errors or shape mismatches. This is done interestingly by getting the range of indices of the Labels array and shuffling it, and selecting those indices by row on the data with the column headers dropped. After that, the data is partitioned into a classic 80-20 split and the labels are onehot encoded for the train and test splits.
## Parameter Initialization  
This model does not make use of biases, only weights. it may be extended to add them in the future, but they were omitted for simplicity and convenience. Weight matrices are commonly initialized randomly in the range [-1, 1] in a given shape. Uiua's random functions currently only support generating floats in the range [0, 1]. This is a problem, as it can lead to unsearched parameter space and worse model performance overall. The function I ended up creating to "randomly" initialize the weight matrices in this range is as follows:  
```Uiua
InitWeights ← ⍉≡°⍆⍉⍜⊏≡°⍆°⊏⍜⊏≡(×¯1)⊚◿(+1⌊×(⧻)⚂)⊸°⍆°⊏gen
```
This behemoth isn't perfect, but it does good enough of a job for us. I understand that this is largely incomprehensible for sane people so I will break the process down:  
```gen``` generates a matrix of shape [N M] with seed S. This is then passed to ```°⊏``` (un-select) which enumerates the indices of an array or matrix. These are then shuffled randomly with ```⊸°⍆``` (by un-sort) and the ```⊸``` (by) operator keeps our indices on the stack before we call our un-sort since we still need them. The portion ```◿(+1⌊×(⧻)⚂)``` basically randomly generates an integer in the range [0, 1), multiplies that by the length of the input array, floors it to an integer, and adds 1 so we can modulo the generated array by our random indices without issue. This is then all coupled together with a ```⊚``` (where) to get all the indices where the values are not equal to 0, multiply the values at those indices by -1, and then select those rows from our ```gen```ed matrix. All of this just to get negative values in our weight matrix. The tail end ```⍉≡°⍆⍉⍜⊏≡°⍆°⊏``` is just a bunch of fluff to try and randomize each of the rows and columns for the matrix, since the way things are being generated as it stands right now results in negative values in the same places in each row. This gives us a *mostly* random weight matrix that fits our needs.  
For LearningRate and Niters, I selected 0.0005 and 500 from some trial and error, feel free to play around with the params as you see fit.  

## Model Architecture  
The model architecture is super straightforward. Batch input of Bx4, $W_1$ of shape 8x4, and $W_2$ of shape 3x8, which eventually yield a Bx3 output of probabilities. The true structure is as follows:  
|Architecture   |
|:-------------:|
|Input          |
|W_1 Matmul     |
|ReLU Activation|
|W_2 Matmul     |
|Softmax        |
|Output Logits  |

## Forward Pass  
The forward pass was very easy to construct, the only quirk it has is that the weights and the ReLU result have to remain on the stack along with our Yhat output. This is made possible with the ```◡``` (below) and ```⟜``` (by) operators, ensuring everything we need is still on the stack. We then apply softmax to our Yhat to get our output logits, and then we are ready for backpropagation.  
## Backward Pass
We are using Categorical Cross Entropy (CCE) Loss as our loss function. For us visually, we like seeing the loss function as we can gauge how well our model is performing. From the model's perspective, it only cares about the gradient of the loss function. Including a loss metric just for viewing would gunk up our stack and make it incredibly unweildy, so we don't actually compute the loss during backpropagation and instead just compute the gradient.  

For Softmaxed CCE, the Jacobian can be simplified to our logits minus the ground truth probabilities (ie. OnehotYTrain). We get the derivative of our output with respect to the loss function by multiplying the Jacobian by $\frac{1}{B}$, where B is our batch size or number of samples. In the functional version, $\frac{1}{B}$ gets pushed on the stack. We don't need it, so we pop it off before continuing with our operations.  

We get our $W_2$ update by matmuling our ReLU matrix with the derivative of our output with respect to the loss function. We keep this on the stack for later.
We then engage in some stack manipulation to get our $W_2$ and the derivative of our output with respect to the loss function primed to matmul to get our derivative of the loss function with respect to the ReLU.  

After getting the derivative of the loss function with respect to the ReLU, we get our ReLU derivative through some stack manipulation and scalar multiply them together to get the derivative of the loss function with respect to the input.  
After matmul with XTrain, this gives us our update for $W_1$.  
## Weight Update  
We use some stack manipulation to filter out the values we need: $W_1$, $W_2$, $\frac{dCCE}{dW_1}$, and $\frac{dCCE}{dW_2}$. We then update them using standard procedure $W_{new} = W_{old} - \eta \Delta W_{old}$. This leaves our new updated weights on the stack, and only those, so that we can start the next iteration of training. 

## Evaluation and Proof of Learning  
The Eval function performs a forward pass with the most recent version of the weights on XTest. Here, the actual CCE function is computed with OnehotYTest hard-coded in so that you can see how well the model is actually performing. From my testing, after a single iteration the model had a CCE loss of 139.4, which is very high. After training at the hyperparameters I had set, I was able to achieve a loss of as low as 1.5. Though it's not as low as we may like to see (ideally close to 0), it is definitely proof of learning and demonstrates that even difficult iterative problems such as Neural Network training **can** be done in languges like Uiua.  

# Future Work  
I hope to add the following to this small project over time:  
* Biases
* Parameter Logging
* Plotting/Graphing
* Extendability for larger networks, more robust training process
* Different network types (CNN, RNN, LSTM, Transformer)
