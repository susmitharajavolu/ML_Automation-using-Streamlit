from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV

import plotly.express as px
import streamlit as st
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="ML Automation",
    page_icon="🤖",
    layout="wide"
)

# Application title
st.title("🤖 Machine Learning Automation")

st.subheader("Build, Train and Optimize Machine Learning Models")

st.write(
    "Welcome to ML Automation! "
    "Upload your dataset and automate your Machine Learning workflow."
)

st.success("Your Streamlit application is running successfully!")
# Sidebar
st.sidebar.title("ML Automation")
st.sidebar.write("Machine Learning Workflow")

menu = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Dataset Upload",
        "Data Overview",
        "EDA",
        "Data Cleaning",
        "Preprocessing",
        "Model Training",
        "Optimization",
        "Results"
    ]
)

# Main dashboard
st.title("🤖 Machine Learning Automation")

st.write(
    "Build, Train and Optimize Machine Learning Models"
)

st.divider()

if menu == "Dashboard":
    st.subheader("Welcome to ML Automation")

    col1, col2, col3 = st.columns(3)

    col1.metric("Workflow", "Automated")
    col2.metric("ML Models", "Multiple")
    col3.metric("Platform", "Streamlit")

    st.info(
        "Use the sidebar to navigate through "
        "the Machine Learning workflow."
    )


elif menu == "Dataset Upload":
    import pandas as pd

    st.subheader("Upload Your Dataset")

    uploaded_file = st.file_uploader(
        "Choose your CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)

        st.success("Dataset uploaded successfully!")

        st.write("### Dataset Preview")
        st.dataframe(df.head())

        st.write("### Dataset Shape")
        st.write("Rows:", df.shape[0])
        st.write("Columns:", df.shape[1])

        st.session_state["df"] = df


elif menu == "Data Overview":

    st.subheader("Dataset Overview")

    if "df" in st.session_state:

        df = st.session_state["df"]

        # Dataset Shape
        col1, col2 = st.columns(2)

        col1.metric("Total Rows", df.shape[0])
        col2.metric("Total Columns", df.shape[1])

        # Dataset Preview
        st.write("### Dataset Preview")
        st.dataframe(df.head())

        # Column Names
        st.write("### Column Names")
        st.write(list(df.columns))

        # Data Types
        st.write("### Data Types")
        st.dataframe(
            df.dtypes.astype(str).reset_index().rename(
                columns={"index": "Column", 0: "Data Type"}
            )
        )

        # Missing Values
        st.write("### Missing Values")
        missing = df.isnull().sum()
        st.dataframe(missing.reset_index().rename(
            columns={"index": "Column", 0: "Missing Values"}
        ))

        # Duplicate Records
        st.write("### Duplicate Records")
        st.write("Total Duplicates:", df.duplicated().sum())

        # Statistical Summary
        st.write("### Statistical Summary")
        st.dataframe(df.describe(include="all").T)

    else:
        st.warning("Please upload a CSV dataset first.")



elif menu == "EDA":

    import plotly.express as px

    st.subheader("Exploratory Data Analysis")

    if "df" in st.session_state:

        df = st.session_state["df"]

        numeric_cols = df.select_dtypes(
            include="number"
        ).columns.tolist()

        categorical_cols = df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        # 1. Histogram
        st.write("### 1. Numerical Data Distribution")

        if numeric_cols:
            selected_num = st.selectbox(
                "Select numerical column",
                numeric_cols
            )

            fig = px.histogram(
                df,
                x=selected_num,
                title=f"Distribution of {selected_num}"
            )

            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No numerical columns available.")

        # 2. Bar Chart
        st.write("### 2. Categorical Data Distribution")

        if categorical_cols:
            selected_cat = st.selectbox(
                "Select categorical column",
                categorical_cols
            )

            counts = df[selected_cat].fillna(
                "Missing"
            ).astype(str).value_counts().head(20).reset_index()

            counts.columns = [selected_cat, "Count"]

            fig = px.bar(
                counts,
                x=selected_cat,
                y="Count",
                title=f"Distribution of {selected_cat}"
            )

            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No categorical columns available.")

        # 3. Correlation Heatmap
        st.write("### 3. Correlation Heatmap")

        if len(numeric_cols) >= 2:

            corr = df[numeric_cols].corr()

            fig = px.imshow(
                corr,
                text_auto=True,
                title="Feature Correlation Heatmap",
                aspect="auto"
            )

            st.plotly_chart(fig, use_container_width=True)

        else:
            st.info("At least two numerical columns are required.")

        # 4. Scatter Plot
        st.write("### 4. Relationship Between Features")

        if len(numeric_cols) >= 2:

            col1, col2 = st.columns(2)

            with col1:
                x_axis = st.selectbox(
                    "Select X-axis",
                    numeric_cols,
                    key="scatter_x"
                )

            with col2:
                y_options = [
                    col for col in numeric_cols
                    if col != x_axis
                ]

                y_axis = st.selectbox(
                    "Select Y-axis",
                    y_options,
                    key="scatter_y"
                )

            fig = px.scatter(
                df,
                x=x_axis,
                y=y_axis,
                title=f"{x_axis} vs {y_axis}"
            )

            st.plotly_chart(fig, use_container_width=True)

        else:
            st.info("At least two numerical columns are required.")

    else:
        st.warning("Please upload a CSV dataset first.")



elif menu == "Data Cleaning":

    st.subheader("Data Cleaning")

    if "df" in st.session_state:

        df = st.session_state["df"].copy()

        # Display missing values
        st.write("### 1. Missing Values")

        missing = df.isnull().sum()

        st.dataframe(
            missing.reset_index().rename(
                columns={"index": "Column", 0: "Missing Values"}
            )
        )

        # Select columns
        st.write("### 2. Select Columns to Clean")

        selected_columns = st.multiselect(
            "Choose columns",
            df.columns.tolist()
        )

        # Select cleaning method
        st.write("### 3. Handle Missing Values")

        method = st.selectbox(
            "Choose cleaning method",
            [
                "Mean",
                "Median",
                "Mode",
                "Drop Rows"
            ]
        )

        if st.button("Clean Missing Values"):

            if not selected_columns:
                st.warning("Please select at least one column.")

            elif method in ["Mean", "Median"]:

                invalid_cols = [
                    col for col in selected_columns
                    if not pd.api.types.is_numeric_dtype(df[col])
                ]

                if invalid_cols:
                    st.error(
                        "Mean and Median can only be used "
                        "with numerical columns: "
                        + ", ".join(invalid_cols)
                    )
                else:
                    for col in selected_columns:
                        if method == "Mean":
                            df[col] = df[col].fillna(df[col].mean())
                        else:
                            df[col] = df[col].fillna(df[col].median())

                    st.session_state["df"] = df
                    st.success("Missing values handled successfully!")

            elif method == "Mode":

                for col in selected_columns:
                    if not df[col].mode().empty:
                        df[col] = df[col].fillna(df[col].mode()[0])

                st.session_state["df"] = df
                st.success("Missing values handled successfully!")

            else:
                df = df.dropna(subset=selected_columns)

                st.session_state["df"] = df
                st.success("Rows with missing values removed!")

        st.divider()

        # Remove duplicates
        st.write("### 4. Remove Duplicate Records")

        st.write(
            "Total Duplicate Rows:",
            df.duplicated().sum()
        )

        if st.button("Remove Duplicates"):

            df = df.drop_duplicates()

            st.session_state["df"] = df

            st.success("Duplicate records removed successfully!")

        st.divider()

        # Final dataset
        st.write("### 5. Cleaned Dataset")

        st.dataframe(st.session_state["df"].head())

        st.write(
            "Final Dataset Shape:",
            st.session_state["df"].shape
        )

    else:
        st.warning("Please upload a CSV dataset first.")


elif menu == "Preprocessing":

    from sklearn.preprocessing import LabelEncoder, StandardScaler

    st.subheader("Data Preprocessing")

    if "df" in st.session_state:

        df = st.session_state["df"].copy()

        st.write("### 1. Select Target Column")

        target_column = st.selectbox(
            "Choose your target column",
            df.columns.tolist()
        )

        st.write("### 2. Feature Scaling")

        apply_scaling = st.checkbox(
            "Apply StandardScaler to numerical features",
            value=True
        )

        if st.button("Apply Preprocessing"):

            # Separate target and features
            X = df.drop(columns=[target_column]).copy()
            y = df[target_column].copy()

            # Encode categorical features
            categorical_cols = X.select_dtypes(
                include=["object", "category", "bool"]
            ).columns.tolist()

            if categorical_cols:
                X = pd.get_dummies(
                    X,
                    columns=categorical_cols,
                    dtype=int
                )

            # Encode categorical target
            if (
                y.dtype == "object"
                or isinstance(y.dtype, pd.CategoricalDtype)
                or pd.api.types.is_bool_dtype(y)
            ):
                encoder = LabelEncoder()
                y = encoder.fit_transform(y)

                st.success("Target column encoded successfully!")

            # Feature scaling
            if apply_scaling:

                numeric_cols = X.select_dtypes(
                    include="number"
                ).columns.tolist()

                if numeric_cols:
                    scaler = StandardScaler()
                    X[numeric_cols] = scaler.fit_transform(
                        X[numeric_cols]
                    )

                    st.success("Feature scaling completed!")

            # Save processed data
            processed_df = X.copy()
            processed_df[target_column] = y

            st.session_state["X_processed"] = X
            st.session_state["y_processed"] = y
            st.session_state["processed_df"] = processed_df
            st.session_state["target_column"] = target_column

            st.success("Data preprocessing completed!")

        # Display processed data
        if "processed_df" in st.session_state:

            st.write("### 3. Processed Dataset")

            st.dataframe(
                st.session_state["processed_df"].head()
            )

            st.write("### 4. Processed Data Shape")

            st.write(
                "Features:",
                st.session_state["X_processed"].shape
            )

            st.write(
                "Target:",
                st.session_state["y_processed"].shape
            )

    else:
        st.warning("Please upload a CSV dataset first.")


elif menu == "Model Training":

    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression, LinearRegression
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.svm import SVC, SVR
    from sklearn.tree import DecisionTreeClassifier

    st.subheader("Train-Test Split and Model Training")

    if "X_processed" in st.session_state:

        X = st.session_state["X_processed"]
        y = st.session_state["y_processed"]

        # Identify problem type
        original_target = st.session_state["df"][
            st.session_state["target_column"]
        ]

        if (
            not pd.api.types.is_numeric_dtype(original_target)
            or original_target.nunique() <= 20
        ):
            problem_type = "Classification"
        else:
            problem_type = "Regression"

        st.write("### 1. Problem Type")
        st.success(f"Detected Problem: {problem_type}")

        # Train-test split
        st.write("### 2. Train-Test Split")

        test_size = st.slider(
            "Select Test Size (%)",
            min_value=10,
            max_value=40,
            value=20,
            step=5
        )

        if st.button("Split Dataset"):

            stratify_data = None

            if problem_type == "Classification":
                counts = pd.Series(y).value_counts()

                if (
                    len(counts) > 1
                    and counts.min() >= 2
                    and int(len(y) * test_size / 100) >= len(counts)
                    and len(y) - int(len(y) * test_size / 100) >= len(counts)
                ):
                    stratify_data = y

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=test_size / 100,
                random_state=42,
                stratify=stratify_data
            )

            st.session_state["X_train"] = X_train
            st.session_state["X_test"] = X_test
            st.session_state["y_train"] = y_train
            st.session_state["y_test"] = y_test
            st.session_state["problem_type"] = problem_type

            st.success("Dataset split successfully!")

        # Display split information
        if "X_train" in st.session_state:

            st.write("### 3. Split Information")

            col1, col2 = st.columns(2)

            col1.metric(
                "Training Rows",
                st.session_state["X_train"].shape[0]
            )

            col2.metric(
                "Testing Rows",
                st.session_state["X_test"].shape[0]
            )

            # Model selection
            st.write("### 4. Select Machine Learning Model")

            if problem_type == "Classification":

                model_name = st.selectbox(
                    "Choose Classification Model",
                    [
                        "Logistic Regression",
                        "Decision Tree",
                        "Random Forest",
                        "SVM"
                    ]
                )

                models = {
                    "Logistic Regression": LogisticRegression(
                        max_iter=1000
                    ),
                    "Decision Tree": DecisionTreeClassifier(
                        random_state=42
                    ),
                    "Random Forest": RandomForestClassifier(
                        n_estimators=100,
                        random_state=42
                    ),
                    "SVM": SVC()
                }

            else:

                model_name = st.selectbox(
                    "Choose Regression Model",
                    [
                        "Linear Regression",
                        "Random Forest",
                        "SVR"
                    ]
                )

                models = {
                    "Linear Regression": LinearRegression(),
                    "Random Forest": RandomForestRegressor(
                        n_estimators=100,
                        random_state=42
                    ),
                    "SVR": SVR()
                }

            # Model training
            if st.button("Train Model"):
             model = models[model_name]
            # Handle missing values automatically
            final_model = make_pipeline(
                SimpleImputer(strategy="median"),
                model
            )
            with st.spinner("Training your model..."):
                final_model.fit(
                    st.session_state["X_train"],
                    st.session_state["y_train"]
                    )
                st.session_state["trained_model"] = final_model
                st.session_state["model_name"] = model_name

                st.success("Model trained successfully!")

    else:
        st.warning(
            "Please upload a dataset and complete preprocessing first."
        )


elif menu == "Optimization":

    st.title("Hyperparameter Optimization")

    if "trained_model" not in st.session_state:
        st.warning("Please train a model first.")

    else:
        st.write("Optimize your model using GridSearchCV.")

        model_name = st.session_state["model_name"]

        param_grid = {}

        if model_name == "Logistic Regression":
            param_grid = {
                "logisticregression__C": [0.1, 1, 10]
            }

        elif model_name == "Decision Tree":
            param_grid = {
                "decisiontreeclassifier__max_depth": [3, 5, 10]
            }

        elif model_name == "Random Forest":
            param_grid = {
                "randomforestclassifier__n_estimators": [50, 100],
                "randomforestclassifier__max_depth": [5, 10]
            }

        elif model_name == "SVM":
            param_grid = {
                "svc__C": [0.1, 1, 10]
            }

        if not param_grid:
            st.warning("Optimization is not configured for this model.")

        elif st.button("Optimize Model"):

            model = st.session_state["trained_model"]

            grid = GridSearchCV(
                estimator=model,
                param_grid=param_grid,
                cv=3,
                scoring="accuracy",
                n_jobs=-1
            )

            with st.spinner("Optimizing model..."):
                grid.fit(
                    st.session_state["X_train"],
                    st.session_state["y_train"]
                )

            st.session_state["best_model"] = grid.best_estimator_

            st.success("Optimization completed!")

            st.subheader("Best Parameters")
            st.write(grid.best_params_)

            st.subheader("Best Score")
            st.write(grid.best_score_)


elif menu == "Results":

    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix,
        mean_absolute_error,
        mean_squared_error,
        r2_score
    )
    import plotly.express as px

    st.subheader("Model Evaluation Results")

    if "trained_model" in st.session_state:

        model = st.session_state.get(
    "best_model",
    st.session_state["trained_model"]
)

        X_test = st.session_state["X_test"]
        y_test = st.session_state["y_test"]

        # Make predictions
        y_pred = model.predict(X_test)

        st.write("### Trained Model")
        st.success(st.session_state["model_name"])

        if st.session_state["problem_type"] == "Classification":

            st.write("### Classification Metrics")

            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(
                y_test, y_pred, average="weighted", zero_division=0
            )
            recall = recall_score(
                y_test, y_pred, average="weighted", zero_division=0
            )
            f1 = f1_score(
                y_test, y_pred, average="weighted", zero_division=0
            )

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Accuracy", f"{accuracy:.4f}")
            col2.metric("Precision", f"{precision:.4f}")
            col3.metric("Recall", f"{recall:.4f}")
            col4.metric("F1 Score", f"{f1:.4f}")

            # Confusion Matrix
            st.write("### Confusion Matrix")

            cm = confusion_matrix(y_test, y_pred)

            fig = px.imshow(
                cm,
                text_auto=True,
                title="Confusion Matrix",
                labels={
                    "x": "Predicted Label",
                    "y": "Actual Label"
                }
            )

            st.plotly_chart(fig, use_container_width=True)

        else:

            st.write("### Regression Metrics")

            mae = mean_absolute_error(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            rmse = mse ** 0.5
            r2 = r2_score(y_test, y_pred)

            col1, col2 = st.columns(2)

            col1.metric("MAE", f"{mae:.4f}")
            col2.metric("MSE", f"{mse:.4f}")

            col3, col4 = st.columns(2)

            col3.metric("RMSE", f"{rmse:.4f}")
            col4.metric("R2 Score", f"{r2:.4f}")

        # Prediction Preview
        st.write("### Prediction Preview")

        results_df = pd.DataFrame({
            "Actual Values": list(y_test),
            "Predicted Values": list(y_pred)
        })

        st.dataframe(results_df.head(10))

    else:
        st.warning("Please train a model first.")

elif page == "Results":

    st.title("Model Results & Evaluation")

    if "trained_model" not in st.session_state:
        st.warning("Please train a model first.")

    else:
        model = st.session_state["trained_model"]

        X_test = st.session_state["X_test"]
        y_test = st.session_state["y_test"]

        predictions = model.predict(X_test)

        st.subheader("Selected Model")
        st.write(st.session_state["model_name"])

        if st.session_state["problem_type"] == "Classification":

            from sklearn.metrics import (
                accuracy_score,
                precision_score,
                recall_score,
                f1_score,
                confusion_matrix
            )

            st.subheader("Evaluation Metrics")

            st.write("Accuracy:", accuracy_score(y_test, predictions))
            st.write("Precision:", precision_score(
                y_test, predictions, average="weighted", zero_division=0
            ))
            st.write("Recall:", recall_score(
                y_test, predictions, average="weighted", zero_division=0
            ))
            st.write("F1 Score:", f1_score(
                y_test, predictions, average="weighted", zero_division=0
            ))

            st.subheader("Confusion Matrix")

            cm = confusion_matrix(y_test, predictions)

            fig = px.imshow(
                cm,
                text_auto=True,
                title="Confusion Matrix"
            )

            st.plotly_chart(fig, use_container_width=True)

        else:

            from sklearn.metrics import (
                mean_absolute_error,
                mean_squared_error,
                r2_score
            )

            st.subheader("Evaluation Metrics")

            st.write("MAE:", mean_absolute_error(y_test, predictions))
            st.write("MSE:", mean_squared_error(y_test, predictions))
            st.write("R2 Score:", r2_score(y_test, predictions))

        st.subheader("Actual vs Predicted")

        results = pd.DataFrame({
            "Actual": y_test,
            "Predicted": predictions
        })

        st.dataframe(results)
        st.subheader("Download Reports")
        # Convert results to CSV
        csv_data = results.to_csv(index=False)
        st.download_button(
            label="Download Prediction Report",
            data=csv_data,
            file_name="prediction_report.csv",
            mime="text/csv"
            )
        # Create evaluation report
        if st.session_state["problem_type"] == "Classification":
            report = pd.DataFrame({
                "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
                "Value": [
                    accuracy_score(y_test, predictions),
                    precision_score(y_test, predictions, average="weighted", zero_division=0),
                    recall_score(y_test, predictions, average="weighted", zero_division=0),
                    f1_score(y_test, predictions, average="weighted", zero_division=0)
                    ]
                    })
        else:
            report = pd.DataFrame({
                "Metric": ["MAE", "MSE", "R2 Score"],
                "Value": [
                mean_absolute_error(y_test, predictions),
                mean_squared_error(y_test, predictions),
                r2_score(y_test, predictions)
                ]
                })
            st.download_button(
            label="Download Evaluation Report",
            data=report.to_csv(index=False),
            file_name="evaluation_report.csv",
            mime="text/csv"
        )
