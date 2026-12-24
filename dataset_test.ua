~ "../nn.ua" ~ Dataset

Dataset "IRIS.csv" "species" "cat" 0.8
⊸Dataset.Data
⤙↘ 1
↙ 1
?
⊸(⊙⊙Dataset.LabelName)
?
⊙∘⊙⨂

# Dsetname ← "IRIS.csv"
# Decode!  ← ≡₀⍣⋕∘ °^ &fras

# Data ← Decode!csv Dsetname
# Data
