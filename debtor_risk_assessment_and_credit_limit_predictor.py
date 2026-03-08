# /// script
# dependencies = ["pyspark"]
# ///

import marimo

__generated_with = "0.20.4"
app = marimo.App(auto_download=["html", "ipynb"])


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Environment Setup
    """)
    return


@app.cell
def _():
    # Import required libraries
    from pyspark.sql import SparkSession
    from pyspark.sql.functions import col, avg, when, lit
    from pyspark.ml.feature import VectorAssembler, StandardScaler
    from pyspark.ml.clustering import KMeans
    from pyspark.ml.evaluation import ClusteringEvaluator, MulticlassClassificationEvaluator
    from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
    from pyspark.ml import Pipeline
    from pyspark.ml.feature import StringIndexer, OneHotEncoder
    from pyspark.ml.tuning import ParamGridBuilder, CrossValidator
    from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
    from pyspark.ml.classification import RandomForestClassifier

    # Initialize Spark Session
    spark = SparkSession.builder \
        .appName("Debtor_Risk_Assessment_Sabin_250136") \
        .master("local[*]") \
        .getOrCreate()

    print("Spark Session Created Successfully!")
    return (
        BinaryClassificationEvaluator,
        ClusteringEvaluator,
        CrossValidator,
        KMeans,
        LogisticRegression,
        MulticlassClassificationEvaluator,
        OneHotEncoder,
        ParamGridBuilder,
        Pipeline,
        RandomForestClassifier,
        StandardScaler,
        StringIndexer,
        VectorAssembler,
        avg,
        col,
        spark,
        when,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Load the Dataset
    """)
    return


@app.cell
def _(spark):
    # Load the dataset
    file_path = "UCI_Credit_Card.csv"
    df = spark.read.csv(file_path, header=True, inferSchema=True)

    # Show the first 5 rows to confirm it loaded
    df.show(5)
    df.printSchema()
    return (df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Spark SQL View
    """)
    return


@app.cell
def _(df, spark):
    # Register as a temporary SQL view
    df.createOrReplaceTempView("credit_data")

    # Execute Spark SQL
    sql_results = spark.sql("""
        SELECT EDUCATION, COUNT(*) as Total_Clients
        FROM credit_data
        GROUP BY EDUCATION
        ORDER BY Total_Clients DESC
    """)

    print("Spark SQL Execution Results:")
    sql_results.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    EDA (Exploratory Data Analysis)
    """)
    return


@app.cell
def _(avg, col, df):
    print("Basic Statistical Summary of Billing Amounts:")
    df.select([f"BILL_AMT{i}" for i in range(1, 4)]).describe().show()

    print("Default Rate Breakdown:")
    df.groupBy("`default.payment.next.month`").count() \
      .withColumn("Percentage", col("count") / df.count() * 100).show()

    print("Average Credit Limit by Education Level:")
    df.groupBy("EDUCATION").agg(avg("LIMIT_BAL").alias("Average_Limit")).show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Data Cleaning
    """)
    return


@app.cell
def _(col, df, when):
    # Rename columns to standard accounting terminology
    df_cleaned = df.withColumnRenamed("LIMIT_BAL", "Credit_Limit") \
                   .withColumnRenamed("default.payment.next.month", "Default_Status")

    # Fix Undocumented Categories in UCI Dataset
    # Education: 0, 5, 6 are undocumented. Group them into 4 (Others).
    # Marriage: 0 is undocumented. Group into 3 (Others).
    df_cleaned = df_cleaned.withColumn(
        "EDUCATION",
        when(col("EDUCATION").isin([0, 5, 6]), 4).otherwise(col("EDUCATION"))
    ).withColumn(
        "MARRIAGE",
        when(col("MARRIAGE") == 0, 3).otherwise(col("MARRIAGE"))
    )

    # Dropping rows with null values to ensure data quality
    df_cleaned = df_cleaned.dropna()

    print("Data Cleaned and Anomalies Fixed!")
    df_cleaned.select("ID", "EDUCATION", "MARRIAGE", "Default_Status").show(5)
    return (df_cleaned,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Feature Engineering
    """)
    return


@app.cell
def _(col, df_cleaned, when):
    # Calculate Utilization Rate
    bill_columns =[col(f"BILL_AMT{i}") for i in range(1, 7)]
    total_bill = sum(bill_columns)

    df_engineered = df_cleaned.withColumn(
        "Utilization_Rate",
        when(col("Credit_Limit") > 0, total_bill / col("Credit_Limit")).otherwise(0.0) # to avoid division by zero
    )

    df_engineered.select("ID", "Credit_Limit", "Utilization_Rate").show(5)
    return (df_engineered,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Data Analysis (Clustering) - The Elbow Method
    """)
    return


@app.cell
def _(
    ClusteringEvaluator,
    KMeans,
    StandardScaler,
    VectorAssembler,
    df_engineered,
):
    # Prepare Features for Clustering (Payment delays + Utilization)
    cluster_cols =[f"PAY_{i}" for i in [0, 2, 3, 4, 5, 6]] + ["Utilization_Rate"]
    assembler = VectorAssembler(inputCols=cluster_cols, outputCol="cluster_features")
    df_cluster = assembler.transform(df_engineered)

    # Scale the features
    scaler = StandardScaler(inputCol="cluster_features", outputCol="scaled_cluster_features")
    scaler_model = scaler.fit(df_cluster)
    df_cluster_scaled = scaler_model.transform(df_cluster)

    # The Elbow Method (Testing K=2 to 6)
    print("Calculating Costs for Elbow Method...")
    for k in range(2, 7):
        kmeans = KMeans(featuresCol="scaled_cluster_features", k=k, seed=42)
        model = kmeans.fit(df_cluster_scaled)

        # Evaluate clustering by computing Silhouette score
        evaluator = ClusteringEvaluator(featuresCol="scaled_cluster_features", metricName="silhouette")
        predictions = model.transform(df_cluster_scaled)
        silhouette = evaluator.evaluate(predictions)

        # model.summary.trainingCost gives the WSSSE (Within Set Sum of Squared Errors)
        wssse = model.summary.trainingCost
        print(f"K = {k} | WSSSE (Elbow metric) = {wssse:.2f} | Silhouette Score = {silhouette:.4f}")
    return (df_cluster_scaled,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Final K-Means Model
    """)
    return


@app.cell
def _(KMeans, df_cluster_scaled):
    # Train final K-Means with K=3
    kmeans_final = KMeans(featuresCol="scaled_cluster_features", k=3, seed=42)
    model_final = kmeans_final.fit(df_cluster_scaled)

    # Assign the Risk Cluster to the dataframe
    df_final_cluster = model_final.transform(df_cluster_scaled)
    df_final_cluster = df_final_cluster.withColumnRenamed("prediction", "Risk_Cluster")

    print("Cluster Centers:")
    for center in model_final.clusterCenters():
        print(center)

    df_final_cluster.groupBy("Risk_Cluster").count().show()
    return (df_final_cluster,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Classification - Handling Class Imbalance
    """)
    return


@app.cell
def _(col, df_final_cluster, when):
    # Calculate the ratio of Non-Defaults (0) to Defaults (1)
    num_negatives = df_final_cluster.filter(col("Default_Status") == 0).count()
    num_positives = df_final_cluster.filter(col("Default_Status") == 1).count()
    balancing_ratio = num_negatives / num_positives

    print(f"Balancing Ratio (0s / 1s): {balancing_ratio:.2f}")

    # Add a class_weight column. If Default=1, give it the balancing weight, else weight is 1.0
    df_weighted = df_final_cluster.withColumn(
        "class_weight",
        when(col("Default_Status") == 1, balancing_ratio).otherwise(1.0)
    )
    return (df_weighted,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Classification - Train/Test Split & Feature Assembly
    """)
    return


@app.cell
def _(OneHotEncoder, Pipeline, StringIndexer, VectorAssembler, df_weighted):
    # One-Hot Encoding for Categorical Variables
    categorical_cols = ["SEX", "EDUCATION", "MARRIAGE"]
    indexers =[StringIndexer(inputCol=c, outputCol=f"{c}_index") for c in categorical_cols]
    encoders = [OneHotEncoder(inputCols=[f"{c}_index" for c in categorical_cols],
                              outputCols=[f"{c}_vec" for c in categorical_cols])]

    # Numerical Features
    num_cols = ["Credit_Limit", "AGE", "Utilization_Rate", "Risk_Cluster"] + [f"PAY_{i}" for i in [0, 2, 3, 4, 5, 6]] + \
               [f"BILL_AMT{i}" for i in range(1, 7)] + \
               [f"PAY_AMT{i}" for i in range(1, 7)]

    # Combine all features
    assembler_inputs = [f"{c}_vec" for c in categorical_cols] + num_cols
    ml_assembler = VectorAssembler(inputCols=assembler_inputs, outputCol="ml_features")

    # Build Pipeline to apply transformations
    pipeline = Pipeline(stages=indexers + encoders + [ml_assembler])
    pipeline_model = pipeline.fit(df_weighted)
    df_ml_ready = pipeline_model.transform(df_weighted)

    # Split data 80% Training, 20% Testing
    train_data, test_data = df_ml_ready.randomSplit([0.8, 0.2], seed=42)
    print("Pipeline Transformation Complete. Data ready for robust ML.")
    print(f"Training Records: {train_data.count()}")
    print(f"Testing Records: {test_data.count()}")
    return num_cols, pipeline_model, test_data, train_data


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Logistic Regression
    """)
    return


@app.cell
def _(
    BinaryClassificationEvaluator,
    LogisticRegression,
    MulticlassClassificationEvaluator,
    test_data,
    train_data,
):
    # Initialize and train LR
    lr = LogisticRegression(featuresCol="ml_features", labelCol="Default_Status", weightCol="class_weight")
    lr_model = lr.fit(train_data)
    lr_predictions = lr_model.transform(test_data)

    # Evaluate LR - Multiclass (Accuracy & F1)
    mc_evaluator = MulticlassClassificationEvaluator(labelCol="Default_Status", predictionCol="prediction")
    lr_accuracy = mc_evaluator.evaluate(lr_predictions, {mc_evaluator.metricName: "accuracy"})
    lr_f1 = mc_evaluator.evaluate(lr_predictions, {mc_evaluator.metricName: "f1"})

    # Evaluate LR - Binary (AUC-ROC)
    binary_evaluator = BinaryClassificationEvaluator(labelCol="Default_Status", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
    lr_auc = binary_evaluator.evaluate(lr_predictions)

    print("--- LOGISTIC REGRESSION RESULTS ---")
    print(f"AUC-ROC: {lr_auc:.4f}")
    print(f"Accuracy: {lr_accuracy:.4f}")
    print(f"F1 Score: {lr_f1:.4f}")
    return lr_accuracy, lr_auc, lr_f1


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Random Forest
    """)
    return


@app.cell
def _(
    BinaryClassificationEvaluator,
    CrossValidator,
    MulticlassClassificationEvaluator,
    ParamGridBuilder,
    RandomForestClassifier,
    test_data,
    train_data,
):
    # Initialize RF
    rf = RandomForestClassifier(featuresCol='ml_features', labelCol='Default_Status', weightCol='class_weight', seed=42)
    paramGrid = ParamGridBuilder().addGrid(rf.maxDepth, [5, 10]).addGrid(rf.numTrees, [20, 50]).build()
    # Create Parameter Grid for Hyperparameter Tuning
    binary_evaluator_1 = BinaryClassificationEvaluator(labelCol='Default_Status', rawPredictionCol='rawPrediction', metricName='areaUnderROC')
    cv = CrossValidator(estimator=rf, estimatorParamMaps=paramGrid, evaluator=binary_evaluator_1, numFolds=3, seed=42)
    print('Training Random Forest with Cross-Validation (This may take a minute...)')
    cv_model = cv.fit(train_data)
    best_rf_model = cv_model.bestModel
    # Standard Binary Evaluator (AUC-ROC is much better than Accuracy for imbalanced data)
    rf_predictions = best_rf_model.transform(test_data)
    rf_auc = binary_evaluator_1.evaluate(rf_predictions)
    # Cross Validation (3-fold)
    mc_evaluator_1 = MulticlassClassificationEvaluator(labelCol='Default_Status', predictionCol='prediction')
    rf_accuracy = mc_evaluator_1.evaluate(rf_predictions, {mc_evaluator_1.metricName: 'accuracy'})
    rf_f1 = mc_evaluator_1.evaluate(rf_predictions, {mc_evaluator_1.metricName: 'f1'})
    print('--- RANDOM FOREST RESULTS ---')
    print(f'AUC-ROC: {rf_auc:.4f}')
    print(f'Accuracy: {rf_accuracy:.4f}')
    # Evaluate AUC-ROC
    # Evaluate Accuracy and F1-Score
    print(f'F1 Score: {rf_f1:.4f}')
    return best_rf_model, rf_accuracy, rf_auc, rf_f1


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    MODEL COMPARISON SUMMARY
    """)
    return


@app.cell
def _(lr_accuracy, lr_auc, lr_f1, rf_accuracy, rf_auc, rf_f1):
    # FINAL MODEL COMPARISON SUMMARY
    print("=========================================================")
    print(f"{'Metric':<15} | {'Logistic Regression':<20} | {'Random Forest':<15}")
    print("=========================================================")
    print(f"{'AUC-ROC':<15} | {lr_auc:<20.4f} | {rf_auc:<15.4f}")
    print(f"{'Accuracy':<15} | {lr_accuracy:<20.4f} | {rf_accuracy:<15.4f}")
    print(f"{'F1-Score':<15} | {lr_f1:<20.4f} | {rf_f1:<15.4f}")
    print("=========================================================")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Top 5 Features
    """)
    return


@app.cell
def _(best_rf_model, num_cols):
    # Extract top 5 feature importances with names
    print("\n--- Top 5 Features (Adjusted for OneHotEncoder Vector Expansion) ---")

    # Manually reconstruct the expanded feature list to match the pipeline's output
    expanded_categorical_cols =[
        "SEX_vec",
        "EDUCATION_vec_1", "EDUCATION_vec_2", "EDUCATION_vec_3",
        "MARRIAGE_vec_1", "MARRIAGE_vec_2"
    ]

    # Combine the expanded categoricals with the numerical columns
    true_feature_names = expanded_categorical_cols + num_cols

    # Extract and map the importances
    importances = best_rf_model.featureImportances.toArray()
    sorted_indices = importances.argsort()[::-1][:5]

    for i in sorted_indices:
        # Safely map the index to the true feature name
        feature_name = true_feature_names[i] if i < len(true_feature_names) else f"Unknown Index {i}"
        print(f"Feature Index {i:<2} | {feature_name:<20} : {importances[i]:.4f}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Export Data for Tableau
    """)
    return


@app.cell
def _(best_rf_model, df_weighted, pipeline_model):
    # Transform the entire dataset using the Pipeline and Random Forest model
    full_ml_ready = pipeline_model.transform(df_weighted)
    full_predictions = best_rf_model.transform(full_ml_ready)

    # Rename the prediction column so it's easy to understand in Tableau
    full_predictions = full_predictions.withColumnRenamed("prediction", "Predicted_Default")

    # Select the necessary columns including the ML Prediction
    tableau_df = full_predictions.select(
        "ID", "Credit_Limit", "Utilization_Rate", "Risk_Cluster",
        "Default_Status", "Predicted_Default",
        "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
        "AGE", "SEX", "EDUCATION"
    )

    # Coalesce to 1 partition to save as a single CSV file
    tableau_df.coalesce(1).write.csv("Tableau_Export_Data", header=True, mode="overwrite")

    print("Data exported successfully with ML Predictions included!")
    return


if __name__ == "__main__":
    app.run()
