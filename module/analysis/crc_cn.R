# Run from the repository root with Rscript module/analysis/crc_cn.R OUTPUT_DIR
suppressPackageStartupMessages(library(glmnet))
dest <- commandArgs(trailingOnly=TRUE)
stopifnot(length(dest) == 1)
dir.create(dest, recursive=TRUE, showWarnings=FALSE)
source_dir <- "module/analysis/source_data/crc/figure6"
read_table <- function(name) read.csv(file.path(source_dir, name), check.names=FALSE)
folds <- read_table("cn_folds.csv")
tab <- read_table("CN_functional_log_features.csv")
x <- data.matrix(tab[,-1])
cohort <- read_table("a_cohort.csv")
y <- as.integer(cohort$group[match(tab$patient, cohort$patient)] == "DII")
ref <- subset(read_table("b_patient_predictions.csv"), method_id == "cn")
probability <- numeric(nrow(x))
for (i in seq_len(nrow(x))) {
    held <- tab$patient[i]
    inner <- subset(folds, held_out == held)
    tr <- match(inner$training_patient, tab$patient)
    stopifnot(length(unique(tr)) == 34, !(i %in% tr), all(inner$fold %in% 1:3))
    set.seed(12345 + held)
    fit <- cv.glmnet(x[tr,], y[tr], family="binomial", alpha=1, lambda=exp(-4*(1:50)/50),
                     foldid=inner$fold, nfolds=3, type.measure="deviance", standardize=TRUE,
                     intercept=TRUE, control=list(maxit=20000, thresh=1e-7), keep=TRUE, parallel=FALSE)
    probability[i] <- predict(fit, newx=x[i,,drop=FALSE], s="lambda.min", type="response")
}
error <- max(abs(probability - ref$probability_DII[match(tab$patient, ref$patient)]))
cat("Maximum held-out probability error", error, "\n")
stopifnot(error < 1e-7)
write.csv(data.frame(patient=tab$patient, binary_DII=y, probability_DII=probability),
          file.path(dest,"functional_cn_predictions.csv"), row.names=FALSE)
