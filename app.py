import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sympy import Matrix

# -------------------- UI --------------------
st.set_page_config(page_title="Student Analyzer", layout="wide")

st.title(" Student Performance Analyzer using Linear Algebra")

st.markdown("""
###  Linear Algebra Workflow
1. Matrix Representation  
2. System of Linear Equations (Ax = b)  
3. Matrix Rank  
4. Matrix Simplification (RREF)  
5. Least Squares Solution  
6. Projection Interpretation  
7. Eigenvalue Analysis (Pattern Discovery)  
8. Final Analysis  
""")

st.sidebar.header("Upload Data")

# -------------------- Upload --------------------
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    df = df.dropna()

    st.subheader(" Raw Data")
    st.write(df)

    if df.shape[1] < 2:
        st.error("Dataset must have at least 2 columns")
        st.stop()

    # -------------------- Columns --------------------
    name_col = df.columns[0]
    marks_df = df.iloc[:, 1:]

    # -------------------- MATRIX --------------------
    A = marks_df.values
    b = np.ones(A.shape[0])

    st.subheader(" Matrix Representation (A)")
    st.write(A)

    # -------------------- SYSTEM --------------------
    st.subheader(" System of Linear Equations")
    st.latex(r"A x = b")

    # -------------------- RANK --------------------
    rank = np.linalg.matrix_rank(A)

    st.subheader(" Matrix Rank")
    st.write(f"Rank of A: {rank}")

    if rank < A.shape[1]:
        st.warning("Some subjects are dependent (redundant)")
    else:
        st.success("All subjects are independent")

    # -------------------- RREF --------------------
    st.subheader(" Matrix Simplification (RREF)")

    rref_matrix, pivots = Matrix(A).rref()
    st.write("RREF of A:")
    st.write(np.array(rref_matrix).astype(float))

    st.write(f"Pivot Columns (Independent Subjects): {pivots}")

    # -------------------- LEAST SQUARES --------------------
    st.subheader(" Least Squares Solution")
    st.latex(r"x = (A^T A)^{-1} A^T b")

    x = np.linalg.pinv(A) @ b

    st.write("Solution vector x (weights):")
    st.dataframe(pd.DataFrame(x, columns=["Weight"]))

    # -------------------- PROJECTION --------------------
    st.subheader("Projection Interpretation")

    projection = A @ x

    st.write("Projection vector:")
    st.dataframe(pd.DataFrame(projection, columns=["Predicted Score"]))

    st.write("""
This projection represents the closest approximation to b in the column space of A.
It minimizes the error ||Ax - b||.
""")

    # -------------------- EIGEN ANALYSIS --------------------
    st.subheader(" Eigenvalue Analysis (Pattern Discovery)")

    cov_matrix = np.cov(A.T)

    eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)

    st.write("Eigenvalues:")
    st.write(eigenvalues)

    st.write("Eigenvectors:")
    st.write(eigenvectors)

    st.write("""
Eigenvalues show importance of subject patterns.
Higher eigenvalues indicate stronger variation (important subjects).
""")

    # -------------------- PREDICTIONS --------------------
    df['Predicted Score'] = projection
    df['Average'] = marks_df.mean(axis=1)

    st.subheader(" Prediction Interpretation")
    st.write("Predicted score approximates overall performance using all subjects.")

    # -------------------- RANKING --------------------
    df = df.sort_values(by='Average', ascending=False)
    df['Rank'] = range(1, len(df)+1)

    # -------------------- PROCESSED DATA --------------------
    st.subheader(" Processed Data")
    st.write(df)

    # -------------------- INSIGHTS --------------------
    weak_students = df[df['Average'] < 40]

    st.subheader(" Insights")
    st.write(f" Topper: {df.iloc[0][name_col]}")
    st.write(f" Class Average: {df['Average'].mean():.2f}")
    st.write(f" Weak Students: {len(weak_students)}")

    # -------------------- SUBJECT DROPDOWN --------------------
    st.subheader(" Subject-wise Detailed View")

    selected_subject = st.selectbox("Select Subject", marks_df.columns)

    sorted_df = df.sort_values(by=selected_subject, ascending=False)

    top_n = 5
    cutoff = sorted_df[selected_subject].iloc[top_n - 1]
    top_students = sorted_df[sorted_df[selected_subject] >= cutoff]

    st.markdown("###  Top Students (with ties)")
    st.write(top_students[[name_col, selected_subject]])

    sorted_df_low = df.sort_values(by=selected_subject, ascending=True)
    cutoff_low = sorted_df_low[selected_subject].iloc[top_n - 1]
    low_students = sorted_df_low[sorted_df_low[selected_subject] <= cutoff_low]

    st.markdown("###  Lowest Students (with ties)")
    st.write(low_students[[name_col, selected_subject]])

    # -------------------- SUBJECT STATS --------------------
    st.subheader(" Subject Statistics")
    st.write(f" Highest: {df[selected_subject].max()}")
    st.write(f" Lowest: {df[selected_subject].min()}")
    st.write(f" Average: {df[selected_subject].mean():.2f}")

    # -------------------- HISTOGRAM --------------------
    st.subheader(" Marks Distribution")

    bins = [20,30,40,50,60,70,80,90,100]

    fig, ax = plt.subplots(figsize=(10,5))
    counts, bin_edges, patches = ax.hist(df[selected_subject], bins=bins, edgecolor='black')

    for count, patch in zip(counts, patches):
        if count > 0:
            x_pos = patch.get_x() + patch.get_width() / 2
            y_pos = patch.get_height()
            ax.text(x_pos, y_pos, int(count), ha='center', va='bottom')

    ax.set_xlabel("Marks Range")
    ax.set_ylabel("Number of Students")
    ax.set_title(f"{selected_subject} Distribution")

    st.pyplot(fig)

    # -------------------- HIGHLIGHT --------------------
    st.subheader(" Highlight Weak Scores")

    threshold = st.slider("Select Weak Threshold", 0, 100, 40)

    def highlight_low(val):
        return "background-color: red; color: white" if val < threshold else ""

    styled = df.style.map(highlight_low, subset=marks_df.columns)
    st.write(styled)

    # -------------------- CRITICAL STUDENTS --------------------
    st.subheader(" Critical Students (≥50% low subjects)")

    low_count = (marks_df < threshold).sum(axis=1)
    total_subjects = marks_df.shape[1]

    df['Low Subject Count'] = low_count
    df['Low %'] = (low_count / total_subjects) * 100

    critical_students = df[df['Low %'] >= 50]

    if len(critical_students) > 0:
        st.error("Students with ≥50% low scores")
        st.write(critical_students[[name_col, 'Low Subject Count', 'Low %']])
    else:
        st.success("No critical students 🎉")

    # -------------------- TOP 10 GRAPH --------------------
    st.subheader(" Top 10 Students Overall")
    st.bar_chart(df.set_index(name_col)['Average'].head(10))

    # -------------------- DOWNLOAD --------------------
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(" Download Results", csv, "results.csv", "text/csv")

else:
    st.info(" Upload CSV to begin")