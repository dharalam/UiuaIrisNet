Data ← ≡₀⍣⋕∘ °csv &fras "IRIS.csv" # load data
# pretty ⊢₅Data

# Discretize labels and re-merge with data
y               ← ⊣⍉Data
Labels          ← ↘ 1 y
YTransform      ← ⊂ (↙ 1 y) ⊛ Labels
X               ← ↘ ¯1 (⍉Data)
TransformedData ← ⍉(⊂ X YTransform)
# pretty ⊢₅TransformedData

# Shuffle dataset randomly
RandIdx     ← ⍉°⍆⇡△Labels
NoHeaders   ← ↘ 1 TransformedData
NumericData ← ⍉(≡⊏ RandIdx ⍉NoHeaders)
# pretty ⊢₅ NumericData

# Onehot Encoding Function
Onehot ← ≡(˜⦷°△)

# Partition dataset into Train and Test (80-20 split)
TrainRange ← ⌈(× 0.8 ⧻NumericData)
TrainData  ← ↙ TrainRange NumericData

XTrain       ← ⍉(↘ ¯1 ⍉TrainData)
YTrain       ← ⍉(↙ ¯1 ⍉TrainData)
OnehotYTrain ← Onehot 3 YTrain

TestRange ← - TrainRange ⧻NumericData
TestData  ← ↙ TestRange NumericData

XTest       ← ⍉(↘ ¯1 ⍉TestData)
YTest       ← ⍉(↙ ¯1 ⍉TestData)
OnehotYTest ← Onehot 3 YTest

# Initialize weight matrices
InitWeights ← ⍉≡°⍆⍉⍜⊏≡°⍆°⊏⍜⊏≡(×¯1)⊚◿(+1⌊×(⧻)⚂)⊸°⍆°⊏gen # Not TRULY random on a range from [-1, 1] but as close to it as I could get
W₁          ← InitWeights [8 4] 42
W₂          ← InitWeights [3 8] 42

LearningRate ← 0.0005
Niters       ← 500

Softmax     ← ÷/+⟜∘(˜ⁿe) $SoftmaxOut
ReLU        ← ↥ 0 $ReLUOut
Matmul      ← ⍉≡≡(/+/×)⊞⊟⍉ $MxOut
Argmax      ← ⊚⦷⊸/↥
CCE         ← × ¯1 (/+/+ (× OnehotYTest (°ₑ(+ (ⁿ(¯100)10)))))
GradSoftCCE ← - OnehotYTrain $GradCCE

# This is a more 'object-oriented-esque' approach I used to get the math down and understand what I needed to do to make the process more condusive to uiua's quirks
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------
# FP ← (
#   # △ XTrain
#   # △ W₁
#   H₁ ← ˜Matmul XTrain ⍉ # First Hidden Layer
#   # △H₁

#   # △W₂
#   A₁ ← ReLU H₁        # ReLU Activation
#   YHat ← ˜Matmul A₁ ⍉ # Second Hidden Layer/Output
#   # △YHat
#   Probabilities ← ≡Softmax YHat # Softmax
#   # △Probabilities
#   CCE ← × ¯1 (\+ (× OnehotYTrain (°ₑ(+ (ⁿ(¯100)10) Probabilities)))) # Loss Fn
#   - OnehotYTrain Probabilities                                       # Jacobian of CCE with Softmax
# )

# This gets W,1 W,2 Probabilities A,1 and Softmaxes the probabilities

# Backprop ← (
#   DcceDz₂ ← × (÷ ⊢△XTrain 1) GradSoftCCE
#   # △DcceDz₂
#   DcceDw₂ ← Matmul A₁ ⍉DcceDz₂ # update for W,2
#   # △DzDw₂₂
#   DcceDA₁ ← Matmul $W₂ DcceDz₂
#   # △DcceDA₁
#   DADz₁₁ ← >0 A₁ # Derivative of ReLU
#   # △DADz₁₁
#   DcceDz₁ ← × DcceDA₁ DADz₁₁
#   # △ DcceDz₁
#   DzDw₁₁ ← XTrain
#   # △ DzDw₁₁
#   DcceDw₁ ← Matmul DzDw₁₁ ⍉DcceDz₁ # update for W,1
#   # △ DcceDw₁
# )

# UpdateWeights ← (
#   - (× LearningRate DcceDw₂) $W₂
#   - (× LearningRate DcceDw₁) $W₁
# )

# ------------------------------------------------------------------------------------------------------------------------------------------------------------------

ForwardPass ← (
  ◡(⟜˜Matmul (ReLU (˜Matmul XTrain))) # Does both matmuls in one go, preserves ReLU result for reuse
  ⊙≡Softmax                           # Softmaxes our output probabilities
)

Backprop ← (
  ⊙⊸GradSoftCCE
  ⊙⊙× (÷ ⊢△XTrain 1)
  ◌              # Pops off the value from the shape division we don't care about
  ◡˜Matmul ⍉     # Gets DzDw,22 and keeps our A,1 and DcceDz,2 on the stack since we still need them
  ◡⊃(⍉⋅⋅⋅⋅∘|⋅⋅∘) # gets W,2 and DcceDz,2 primed for matmul
  ⍉Matmul        # gets DcceDA,1
  >0(◡⋅⋅∘)       # gets DADz,11 (ReLU derivative)
  ×              # multiplies for DcceDz,1
  ⍉Matmul XTrain # DcceDw,1
)

WUpdate ← (
  ⊃(⊙⋅⋅⋅∘|⋅⊙⋅⋅⋅∘)       # separates the values we need from the stack
  - (× LearningRate)    # W,1 updated
  ⊙(- (× LearningRate)) # W,2 updated
)

# WUpdate Backprop ForwardPass ⍉W₁ ⍉W₂ # full single pass broken down using the stack for variable storage

⍥(WUpdate Backprop ForwardPass) Niters ⍉W₁ ⍉W₂ # go through your iterations

Eval ← (
  # args are Sample W,1 W,2
  (˜Matmul (ReLU (˜Matmul XTest))) # Evaluating on Test Data
  ≡Softmax
  ⊸CCE # Actual CCE loss is computed with OnehotYTest for model interpretability
  ⊙≡Argmax
)

Eval
