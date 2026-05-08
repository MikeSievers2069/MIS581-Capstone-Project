############################################################
# MIS581 CAPSTONE — SECOM DATASET FULL PIPELINE
# Author: Michael
# Description: Full workflow for cleaning the SECOM dataset,
# running PCA, training a Random Forest, and spitting out
# all the plots/tables the project needs.
############################################################

library(tidyverse)
library(caret)
library(randomForest)
library(ggplot2)
library(reshape2)
library(pROC)
library(gridExtra)

set.seed(123)

############################################################
# 1. LOAD DATA
############################################################

# Load the SECOM data from your actual file path.
# This assumes your CSV already has the label column included.
secom_path <- "C:/Users/mcjab/Documents/MIS510PortfolioProject/secom2.csv"

secom <- read.csv(secom_path)

# Make sure the label column is treated as a factor.
# If your CSV uses a different column name, just tweak this.
if (!"label" %in% names(secom)) {
  stop("Your CSV needs a 'label' column. Check the file and update the script if needed.")
}

secom$label <- as.factor(secom$label)

############################################################
# 2. CLEANING & PREPROCESSING
############################################################

# Figure out which columns are basically useless (tons of missing values).
missing_pct <- colMeans(is.na(secom))

# Drop columns that are more missing than not.
secom_clean <- secom[, missing_pct < 0.5]

# Fill in the remaining missing values with medians.
# Not fancy, but it works and keeps the model from exploding.
for (col in names(secom_clean)) {
  if (is.numeric(secom_clean[[col]])) {
    secom_clean[[col]][is.na(secom_clean[[col]])] <- median(secom_clean[[col]], na.rm=TRUE)
  }
}

# Remove columns that have almost no variation.
# These add nothing except noise.
nzv <- nearZeroVar(secom_clean)
secom_clean <- secom_clean[, -nzv]

# Split features and labels.
X <- secom_clean %>% select(-label)
y <- secom_clean$label

############################################################
# 3. PCA
############################################################

# Run PCA to shrink the feature space.
pca_model <- prcomp(X, center=TRUE, scale.=TRUE)

# Scree plot
png("pca_scree_plot.png", width=800, height=600)
plot(pca_model, type="l", main="PCA Scree Plot")
dev.off()

# Save PCA loadings
pca_loadings <- as.data.frame(pca_model$rotation)
write.csv(pca_loadings, "pca_loadings.csv", row.names=TRUE)

# Keep enough components to explain 95% of the variance.
var_explained <- cumsum(pca_model$sdev^2 / sum(pca_model$sdev^2))
num_components <- which(var_explained >= 0.95)[1]

X_pca <- as.data.frame(pca_model$x[, 1:num_components])

############################################################
# 4. TRAIN/TEST SPLIT
############################################################

train_idx <- createDataPartition(y, p=0.8, list=FALSE)
X_train <- X_pca[train_idx, ]
X_test  <- X_pca[-train_idx, ]
y_train <- y[train_idx]
y_test  <- y[-train_idx]

############################################################
# 5. RANDOM FOREST MODEL
############################################################

rf_model <- randomForest(
  x = X_train,
  y = y_train,
  ntree = 500,
  mtry = floor(sqrt(ncol(X_train))),
  importance = TRUE
)

saveRDS(rf_model, "rf_model.rds")

importance_df <- as.data.frame(importance(rf_model))
write.csv(importance_df, "rf_feature_importance.csv")

png("rf_feature_importance.png", width=800, height=600)
varImpPlot(rf_model, main="Random Forest Feature Importance")
dev.off()

############################################################
# 6. MODEL EVALUATION
############################################################

rf_pred <- predict(rf_model, X_test)
rf_prob <- predict(rf_model, X_test, type="prob")[,2]

conf_mat <- confusionMatrix(rf_pred, y_test)
write.csv(as.data.frame(conf_mat$table), "confusion_matrix.csv")

roc_obj <- roc(as.numeric(y_test), rf_prob)

png("roc_curve.png", width=800, height=600)
plot(roc_obj, main="ROC Curve — Random Forest")
dev.off()

############################################################
# 7. SUMMARY STATISTICS
############################################################

summary_stats <- X %>% summarise(across(everything(), list(
  mean = mean,
  sd = sd,
  min = min,
  max = max
)))

write.csv(summary_stats, "summary_statistics.csv")

############################################################
# 8. CORRELATION HEATMAP
############################################################

corr_matrix <- cor(X)
png("correlation_heatmap.png", width=1000, height=800)
heatmap(corr_matrix, main="Correlation Heatmap")
dev.off()

############################################################
# 9. DONE
############################################################

cat("All analysis complete. Everything saved to your working directory.\n")
