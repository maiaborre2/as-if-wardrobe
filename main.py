
# As If! Wardrobe
# Fashion Data Analysis Project

# Import the libraries that i will use in this project
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. INITIAL EXPLORATION OF THE DATASET

# Read the fashion dataset
# The CSV file is stored inside the data folder

try:
    df = pd.read_csv("data/styles.csv",on_bad_lines="skip")

    print("\nWELCOME TO AS IF! WARDROBE!")
    print("Fashion Data Analysis Project")
    
    # Display the first 5 rows of the dataset
    print("\nFirst 5 rows of the dataset:")
    print(df.head())

    # Display the last 5 rows of the dataset
    print("\nLast 5 rows of the dataset:")
    print(df.tail())

    # Show general information about the dataset
    print("\nGeneral information about the dataset:")
    df.info()

    # Show the number of rows and columns
    print("\nDataset dimensions:")
    print("Number of rows:", df.shape[0])
    print("Number of columns:", df.shape[1])

    # Display the data types of each column
    print("\nData types of the columns:")
    print(df.dtypes)

except FileNotFoundError:
    print("Error: The dataset file could not be found.")

except Exception as e:
    print("Something went wrong while reading the dataset:", e)

# 2. DATA CLEANING AND PREPROCESSING

# Check how many missing values there are in each column
print("\nMissing values in each column:")
print(df.isnull().sum())

# Calculate the total number of missing values
total_missing = df.isnull().sum().sum()

print("\nTotal missing values:", total_missing)

# Function to clean missing values and possible outliers
def clean_missing_values(data):

    # Make a copy of the dataset
    data = data.copy()

    # Go through every column
    for column in data.columns:

        # Check if the column has missing values
        if data[column].isnull().sum() > 0:

            # Use median for numerical columns
            if pd.api.types.is_numeric_dtype(data[column]):

                median_value = data[column].median()
                data[column] = data[column].fillna(median_value)

                print(column, "-> Missing values replaced with median:", median_value)

            # Use mode for text columns
            else:

                mode_value = data[column].mode()[0]
                data[column] = data[column].fillna(mode_value)

                print(column, "-> Missing values replaced with mode:", mode_value)

    # If there are no missing values, check for numerical outliers
    if data.isnull().sum().sum() == 0:

        for column in data.select_dtypes(include=np.number).columns:

            # Calculate mean and standard deviation
            mean_value = data[column].mean()
            std_value = data[column].std()

            # Define the limits
            lower_limit = mean_value - 2 * std_value
            upper_limit = mean_value + 2 * std_value

            # Find values outside the limits
            outliers = (data[column] < lower_limit) | (data[column] > upper_limit)

            # Replace outliers using median
            if outliers.any():

                median_value = data[column].median()
                data.loc[outliers, column] = median_value

                print(column, "-> Outliers replaced with median:", median_value)

    return data



# Apply the cleaning function to our dataset
df = clean_missing_values(df)

# Check if there are still missing values
print("\nMissing values after cleaning:")
print(df.isnull().sum())

# Check the data types of the columns
print("\nData types before conversion:")
print(df.dtypes)

# Convert the year column to integer
df["year"] = df["year"].astype(int)

print("\nData types after conversion:")
print(df.dtypes)

# Rename columns to make them easier to work with
df.columns = df.columns.str.lower()

print("\nUpdated column names:")
print(df.columns.tolist())

# Display the cleaned dataset
print("\nCleaned dataset:")
print(df.head())

print("\nFinal dataset information:")
df.info()


# 3. EXPLORATORY DATA ANALYSIS (EDA)

# Calculate basic statistics for product years
print("\nBasic statistics of fashion product years:")

# Select the year column
year_data = df["year"]

# Calculate the mean
print("\nMean:", np.mean(year_data))

# Calculate the median
print("Median:", np.median(year_data))

# Calculate the standard deviation
print("Standard deviation:", np.std(year_data))

# Create a histogram to show the distribution of product years
plt.figure(figsize=(10, 5))

sns.histplot(data=df, x="year", bins=20, color="pink")

plt.title("Distribution of Fashion Products by Year")
plt.xlabel("Year")
plt.ylabel("Number of Products")

plt.show(block=False)
plt.pause(2)
plt.close()

# Create a boxplot to identify possible outliers in product years
plt.figure(figsize=(10, 4))

sns.boxplot(data=df, x="year", color="lightblue")

plt.title("Boxplot of Fashion Product Years")
plt.xlabel("Year")

plt.show(block=False)
plt.pause(2)
plt.close()

# Analyse correlations between numerical variables
correlation = df.select_dtypes(include=np.number).corr()

print("\nCorrelation between numerical variables:")
print(correlation)

# Create a correlation heatmap
plt.figure(figsize=(8, 6))

sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")

plt.title("Correlation between Fashion Dataset Variables")

plt.show(block=False)
plt.pause(2)
plt.close()


# 4. DATA MANIPULATION USING CONDITIONALS AND LOOPS

# Filter products by colour
print("\nBlack fashion products:")

black_products = df[df["basecolour"] == "Black"]

print(black_products[["productdisplayname", "gender", "basecolour"]].head(10))

# Filter products by season
print("\nSummer fashion products:")

summer_products = df[df["season"] == "Summer"]

print(summer_products[["productdisplayname", "season"]].head(10))

# Filter products for women
print("\nFashion products for women:")

women_products = df[df["gender"] == "Women"]

print(women_products[["productdisplayname", "gender"]].head(10))

# Create a new column to calculate product age
current_year = 2026

df["product_age"] = current_year - df["year"]

print("\nProducts with their calculated age:")

print(df[["productdisplayname", "year", "product_age"]].head(10))

# Count the number of products in each season using a loop
print("\nNumber of products by season:")

seasons = df["season"].unique()

for season in seasons:

    # Filter products belonging to the current season
    season_products = df[df["season"] == season]

    # Count the products
    total_products = len(season_products)

    print(season, ":", total_products, "products")

print("\nData manipulation completed successfully!")


# 5. EXCEPTION HANDLING

# Create a custom exception for the fashion analysis
class FashionDataError(Exception):
    pass


print("\nEXCEPTION HANDLING")

try:

    # Check if the dataset is empty
    if df.empty:
        raise FashionDataError("The fashion dataset is empty.")

    # Check if the required columns exist
    required_columns = ["gender", "basecolour", "season", "year"]

    for column in required_columns:

        if column not in df.columns:
            raise FashionDataError("Missing required column: " + column)

    print("Dataset validation completed successfully!")

except FashionDataError as e:

    print("Fashion data error:", e)

except Exception as e:

    print("Unexpected error:", e)


# 6. ADDITIONAL FASHION ANALYSIS

print("\nADDITIONAL FASHION ANALYSIS")

# Analyse the most popular colours
print("\nTop 10 most popular fashion colours:")

top_colours = df["basecolour"].value_counts().head(10)

print(top_colours)

# Create a bar chart for the most popular colours
plt.figure(figsize=(10, 5))

top_colours.plot(kind="bar", color="pink")

plt.title("Top 10 Most Popular Fashion Colours")
plt.xlabel("Colour")
plt.ylabel("Number of Products")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()


# Analyse the most common product categories
print("\nTop 10 most common product categories:")

top_categories = df["articletype"].value_counts().head(10)

print(top_categories)

# Create a bar chart for product categories
plt.figure(figsize=(10, 5))

top_categories.plot(kind="bar", color="lightblue")

plt.title("Top 10 Most Common Fashion Products")
plt.xlabel("Product Type")
plt.ylabel("Number of Products")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()


# Analyse products by gender
print("\nNumber of products by gender:")

gender_counts = df["gender"].value_counts()

print(gender_counts)

# Create a pie chart for gender distribution
plt.figure(figsize=(7, 7))

plt.pie(
    gender_counts,
    labels=gender_counts.index,
    autopct="%1.1f%%",
    startangle=90,
    colors=["pink", "lightblue", "lightgreen"]
)

plt.title("Fashion Products by Gender")

plt.show()

print("\nAdditional fashion analysis completed successfully!")
print("\nAS IF! WARDROBE PROJECT COMPLETED!")


# 7. FASHION TRENDS ANALYSIS

print("\nFASHION TRENDS ANALYSIS")

# Analyse products by usage
print("\nNumber of products by usage:")

usage_counts = df["usage"].value_counts()

print(usage_counts)

# Create a bar chart for product usage
plt.figure(figsize=(10, 5))

usage_counts.plot(kind="bar", color="plum")

plt.title("Fashion Products by Usage")
plt.xlabel("Usage")
plt.ylabel("Number of Products")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()


# Analyse products by season
print("\nNumber of products by season:")

season_counts = df["season"].value_counts()

print(season_counts)

# Create a pie chart for seasonal distribution
plt.figure(figsize=(7, 7))

plt.pie(
    season_counts,
    labels=season_counts.index,
    autopct="%1.1f%%",
    startangle=90,
    colors=["pink", "lightblue", "lightgreen", "plum"]
)

plt.title("Fashion Products by Season")

plt.show()


# Analyse the most popular colours in each season
print("\nMost popular colours by season:")

for season in df["season"].unique():

    print("\nSeason:", season)

    seasonal_products = df[df["season"] == season]

    popular_colours = seasonal_products["basecolour"].value_counts().head(5)

    print(popular_colours)


print("\nFashion trends analysis completed successfully!")


# 6. FASHION DATA VISUALIZATION

print("\nFASHION DATA VISUALIZATION")

# 1. Top 10 most popular colours

plt.figure(figsize=(10, 6))

top_colours = df["basecolour"].value_counts().head(10)

sns.barplot(
    x=top_colours.values,
    y=top_colours.index,
    color="pink"
)

plt.title("Top 10 Most Popular Fashion Colours")
plt.xlabel("Number of Products")
plt.ylabel("Colour")

plt.tight_layout()
plt.show()


# 2. Number of products by season

plt.figure(figsize=(8, 5))

season_counts = df["season"].value_counts()

sns.barplot(
    x=season_counts.index,
    y=season_counts.values,
    color="lightblue"
)

plt.title("Number of Fashion Products by Season")
plt.xlabel("Season")
plt.ylabel("Number of Products")

plt.tight_layout()
plt.show()


# 3. Number of products by gender

plt.figure(figsize=(8, 5))

gender_counts = df["gender"].value_counts()

plt.pie(
    gender_counts.values,
    labels=gender_counts.index,
    autopct="%1.1f%%",
    colors=["pink", "lightblue", "lightgreen"],
    startangle=90
)

plt.title("Fashion Products Distribution by Gender")
plt.tight_layout()
plt.show()


# 4. Number of products by category

plt.figure(figsize=(12, 6))

category_counts = df["mastercategory"].value_counts()

sns.barplot(
    x=category_counts.values,
    y=category_counts.index,
    color="plum"
)

plt.title("Number of Fashion Products by Category")
plt.xlabel("Number of Products")
plt.ylabel("Category")

plt.tight_layout()
plt.show()


print("\nFashion data visualization completed successfully!")



# 7. FASHION DATA ANALYSIS CONCLUSIONS

print("\nFASHION DATA ANALYSIS CONCLUSIONS")

# Find the most popular colour
most_popular_colour = df["basecolour"].value_counts().idxmax()

# Find the most popular season
most_popular_season = df["season"].value_counts().idxmax()

# Find the most common gender
most_common_gender = df["gender"].value_counts().idxmax()

# Find the most common product category
most_common_category = df["articletype"].value_counts().idxmax()

# Find the most common usage
most_common_usage = df["usage"].value_counts().idxmax()

# Display the conclusions
print("\n1. Most popular fashion colour:")
print(most_popular_colour)

print("\n2. Most popular fashion season:")
print(most_popular_season)

print("\n3. Gender with the highest number of products:")
print(most_common_gender)

print("\n4. Most common fashion product category:")
print(most_common_category)

print("\n5. Most common product usage:")
print(most_common_usage)

# Display the total number of products analysed
print("\n6. Total number of fashion products analysed:")
print(len(df))

print("\nFashion analysis conclusions completed successfully!")

print("\n==========================================")
print("THANK YOU FOR VISITING AS IF! WARDROBE!")
print("FASHION DATA ANALYSIS PROJECT COMPLETED!")
print("==========================================")












