/** Student Name: Jonathan Matters 
 * Student ID: 3718743 
 * Date: 2024-06-30 
 * Assignment #3 
 * Program Name: PenguinClassifier.java, 
 * Description: This program is a demonstration of using the Weka library to build and evaluate a decision tree classifier on the Palmer Penguins dataset.
*/

/**Documentation
 * Purpose: 
 * The purpose of this program is to load the Palmer Penguins dataset, build a decision tree classifier using the J48 algorithm, and evaluate its performance using 10-fold cross-validation. The program will print a summary of the evaluation results, class-wise performance details, a confusion matrix, and the structure of the decision tree model to the terminal. This is done in an effort to demonstrate the uses of the Weka library for machine learning tasks.
 *  
 * Code Behaviour: 
 * The program starts by loading the dataset from a CSV file, then it builds a decision tree model using the J48 algorithm. After building the model, it evaluates its performance using 10-fold cross-validation and prints various evaluation metrics and the structure of the decision tree to the terminal. The program does not take any user input and runs automatically when executed.
 * However, the program is written in such a way that it can be easily modified to use a different dataset or to change the random seed for cross-validation if needed. The program also includes error handling to catch any exceptions that may occur during the loading of the dataset, building of the model, or evaluation, ensuring that it provides useful feedback in case of issues with the dataset. 
 * 
 * Particulars: 
 * J48 was the tree selected because it is a well-known decision tree algorithm. It is also easily explainable, which is better for a demonstration where the purpose is to show the Weka library not the teach data science. 
 * 
 * Compilation and Execution Instructions: 
 * To compile and execute this program, follow these steps: 
 * 1. Ensure you have the Weka library (weka.jar) downloaded and available on your system. 
 * 2. Save the code in a file named PenguinClassifier.java.
 * 3. Place the penguins.csv dataset in the same directory as PenguinClassifier.java, or update the file path in the code to point to the correct location of the dataset.
 * 4. Open a terminal and navigate to the directory where PenguinClassifier.java is located.
 * 5. Compile the program using the following command, making sure to include the Weka library in the classpath:
 *    javac -cp weka.jar PenguinClassifier.java
 * 6. Run the program using the following command, again including the Weka library in the classpath:
 *   java -cp ".;weka.jar" PenguinClassifier
 * 
 *      If you are using Java 9 or later, you may see warnings about the Java module system and ClassLoader.defineClass. To suppress these and allow Weka’s reflective access, add the following option after the java command:
 *          --add-opens java.base/java.lang=ALL-UNNAMED
 *      So you can run the program with the following command (instead of the comand in step 6):
 *          java --add-opens java.base/java.lang=ALL-UNNAMED -cp ".;weka.jar" PenguinClassifier
 * 
 * Class:
 * PenguinClassifier
 * 
 * Instance Variables:
 * csvFile: A File object representing the penguins.csv dataset.
 * loader: A CSVLoader object used to load the dataset from the CSV file.
 * data: An Instances object that holds the loaded dataset.
 * tree: A J48 object representing the decision tree classifier.
 * evaluation: An Evaluation object used to evaluate the performance of the decision tree model.
 * 
*/ 

/** Test Plan
 * Test Case 1:
 * Description: This test case checks the basic functionality of the program by running it with the default dataset (penguins.csv) and ensuring that it loads the data, builds the model, and prints the evaluation results without any errors. 
 * 
 * Input: No input
 * 
 * Expected Output:
 * === Palmer Penguins: J48 Decision Tree Classifier ===
 *
 * Dataset summary:
 * Total Penguins: 344
 * Total Number of Penguin Attributes: 17
 * Attribute to Predict: Species
 * 
 * === Evaluation Summary ===
 * 
 * Correctly Classified Instances         335               97.3837 %
 * Incorrectly Classified Instances         9                2.6163 %
 * Kappa statistic                          0.959 
 * Mean absolute error                      0.0239
 * Root mean squared error                  0.1316
 * Relative absolute error                  5.644  %
 * Root relative squared error             28.5932 %
 * Total Number of Instances              344     
 * 
 * 
 * === Detailed Accuracy By Class ===
 * 
 *                  TP Rate  FP Rate  Precision  Recall   F-Measure  MCC      ROC Area  PRC Area  Class
 *                  0.967    0.016    0.980      0.967    0.974      0.953    0.976     0.968     Adelie Penguin (Pygoscelis adeliae)
 *                 0.971    0.018    0.930      0.971    0.950      0.937    0.967     0.835     Chinstrap penguin (Pygoscelis antarctica)
 *                 0.984    0.005    0.992      0.984    0.988      0.981    0.994     0.988     Gentoo penguin (Pygoscelis papua)
 * Weighted Avg.    0.974    0.012    0.974      0.974    0.974      0.960    0.981     0.949     
 *
 * 
 * === Confusion Matrix ===
 *
 *    a   b   c   <-- classified as
 *  147   4   1 |   a = Adelie Penguin (Pygoscelis adeliae)
 *   2  66   0 |   b = Chinstrap penguin (Pygoscelis antarctica)
 *   1   1 122 |   c = Gentoo penguin (Pygoscelis papua)
 *
 * === Decision Tree Model ===
 * J48 pruned tree
 * ------------------
 * 
 * Flipper Length (mm) <= 206
 * |   Culmen Length (mm) <= 43.3
 * |   |   Delta 13 C (o/oo) <= -25.01745: Adelie Penguin (Pygoscelis adeliae) (137.94/0.4)
 * |   |   Delta 13 C (o/oo) > -25.01745
 * |   |   |   Culmen Length (mm) <= 40.8: Adelie Penguin (Pygoscelis adeliae) (7.73/0.02)
 * |   |   |   Culmen Length (mm) > 40.8: Chinstrap penguin (Pygoscelis antarctica) (5.2/0.2)
 * |   Culmen Length (mm) > 43.3
 * |   Island = Torgersen: Adelie Penguin (Pygoscelis adeliae) (2.18)
 * |   Island = Biscoe: Gentoo penguin (Pygoscelis papua) (2.18/1.0)
 * |   Island = Dream: Chinstrap penguin (Pygoscelis antarctica) (59.0/1.0)
 * Flipper Length (mm) > 206
 * |   Island = Torgersen: Adelie Penguin (Pygoscelis adeliae) (1.38)
 * |   Island = Biscoe: Gentoo penguin (Pygoscelis papua) (122.38)
 * |   Island = Dream: Chinstrap penguin (Pygoscelis antarctica) (6.0/1.0)
 * 
 * Number of Leaves  :     9
 * 
 * Size of the tree :      15
 *
 * Actual Output:
 * 
 * Unable to make protected final java.lang.Class java.lang.ClassLoader.defineClass(java.lang.String,byte[],int,int,java.security.ProtectionDomain) throws java.lang.ClassFormatError accessible: module java.base does not "opens java.lang" to unnamed module @ee7d9f1
Add --add-opens java.base/java.lang=ALL-UNNAMED as an option after the java command.
Unable to make protected final java.lang.Class java.lang.ClassLoader.defineClass(java.lang.String,byte[],int,int,java.security.ProtectionDomain) throws java.lang.ClassFormatError accessible: module java.base does not "opens java.lang" to unnamed module @ee7d9f1
Add --add-opens java.base/java.lang=ALL-UNNAMED as an option after the java command.
Unable to make protected final java.lang.Class java.lang.ClassLoader.defineClass(java.lang.String,byte[],int,int,java.security.ProtectionDomain) throws java.lang.ClassFormatError accessible: module java.base does not "opens java.lang" to unnamed module @ee7d9f1
Add --add-opens java.base/java.lang=ALL-UNNAMED as an option after the java command.

=== Palmer Penguins: J48 Decision Tree Classifier ===

Dataset summary:
Total Penguins: 344
Total Number of Penguin Attributes: 17
Attribute to Predict: Species

=== Evaluation Summary ===

Correctly Classified Instances         335               97.3837 %
Incorrectly Classified Instances         9                2.6163 %
Kappa statistic                          0.959 
Mean absolute error                      0.0239
Root mean squared error                  0.1316
Relative absolute error                  5.644  %
Root relative squared error             28.5932 %
Total Number of Instances              344     


=== Detailed Accuracy By Class ===

                 TP Rate  FP Rate  Precision  Recall   F-Measure  MCC      ROC Area  PRC Area  Class
                 0.967    0.016    0.980      0.967    0.974      0.953    0.976     0.968     Adelie Penguin (Pygoscelis adeliae)
                 0.971    0.018    0.930      0.971    0.950      0.937    0.967     0.835     Chinstrap penguin (Pygoscelis antarctica)
                 0.984    0.005    0.992      0.984    0.988      0.981    0.994     0.988     Gentoo penguin (Pygoscelis papua)
Weighted Avg.    0.974    0.012    0.974      0.974    0.974      0.960    0.981     0.949     


=== Confusion Matrix ===

   a   b   c   <-- classified as
 147   4   1 |   a = Adelie Penguin (Pygoscelis adeliae)
   2  66   0 |   b = Chinstrap penguin (Pygoscelis antarctica)
   1   1 122 |   c = Gentoo penguin (Pygoscelis papua)

=== Decision Tree Model ===
J48 pruned tree
------------------

Flipper Length (mm) <= 206
|   Culmen Length (mm) <= 43.3
|   |   Delta 13 C (o/oo) <= -25.01745: Adelie Penguin (Pygoscelis adeliae) (137.94/0.4)
|   |   Delta 13 C (o/oo) > -25.01745
|   |   |   Culmen Length (mm) <= 40.8: Adelie Penguin (Pygoscelis adeliae) (7.73/0.02)
|   |   |   Culmen Length (mm) > 40.8: Chinstrap penguin (Pygoscelis antarctica) (5.2/0.2)
|   Culmen Length (mm) > 43.3
|   |   Island = Torgersen: Adelie Penguin (Pygoscelis adeliae) (2.18)
|   |   Island = Biscoe: Gentoo penguin (Pygoscelis papua) (2.18/1.0)
|   |   Island = Dream: Chinstrap penguin (Pygoscelis antarctica) (59.0/1.0)
Flipper Length (mm) > 206
|   Island = Torgersen: Adelie Penguin (Pygoscelis adeliae) (1.38)
|   Island = Biscoe: Gentoo penguin (Pygoscelis papua) (122.38)
|   Island = Dream: Chinstrap penguin (Pygoscelis antarctica) (6.0/1.0)

Number of Leaves  :     9

Size of the tree :      15
 * 
 * Explanation: The actual output should match the expected output. The output of the Weka Machine Learning is as expected. However, there are some warnings about the Java module system and accessibility of certain classes. The warnings about ClassLoader.defineClass are caused by the Java module system in Java 9+ when Weka uses reflection to load classes. They do not affect the correctness of the program. To suppress them and allow reflective access, run the program with: --add-opens java.base/java.lang=ALL-UNNAMED. This option is also provided in documentation block 2. 
 * 
 * Test Case 2:
 * Description: This test case checks the error handling of the program by running it without the penguins.csv file in the directory. 
 * Input: No input 
 * 
 * Expected Output:
 * CSV not found
 * 
 * Actual Output:
 * CSV not found

 * Limitations: 
 * The program does not handle any user input. Future improvements should allow the user to specify an alternate dataset and the seed for cross-validation as arguments to be passed into the program.
 */

// Importing the required classes and packages for the program. We need to import classes for file handling (File), random number generation (Random), and various Weka classes for machine learning tasks (Evaluation, J48, Instances, CSVLoader). These imports allow us to use the functionality provided by these classes in our program, such as loading data, building a decision tree model, and evaluating its performance.
import java.io.File;
import java.util.Random;

import weka.classifiers.Evaluation;
import weka.classifiers.trees.J48;
import weka.core.Instances;
import weka.core.converters.CSVLoader;



public class PenguinClassifier {

    // Instance variables: that the classifier object will use to store the dataset, the model, and the evaluation results. So that they will be accesible to all methods in the class.
    private File csvFile; // A File object representing the penguins.csv dataset.
    private CSVLoader loader; // A CSVLoader object used to load the dataset from the CSV file.
    private Instances data; // An Instances object that holds the loaded dataset.
    private J48 tree; // A J48 object representing the decision tree classifier.
    private Evaluation evaluation; // An Evaluation object used to evaluate the performance of the decision tree model.

    // Public method that runs all the other methods in the correct order. This is the method that main will call.
    public void run() throws Exception {
        loadData();
        buildModel();
        evaluateModel();
        printResults();
    }

    //Loads data from the CSV
    private void loadData() throws Exception {
        loader = new CSVLoader(); // Creates a new CSVLoader object to load the dataset from the CSV file.
        csvFile = new File("penguins.csv"); // Creates a new File object representing the penguins.csv dataset in a format that Weka can use.

        if (!csvFile.exists()) { // Checks if the CSV file exists. If it does not exist, it prints an error message and exits the program. So this does not create a silent failure if the dataset is not found, but instead provides feedback to the user about the issue.
            System.err.println("CSV not found");
            System.exit(1);
        }

        loader.setSource(csvFile); // Sets the source of the CSVLoader to the csvFile, which is the penguins.csv dataset.
        data = loader.getDataSet(); // Loads the dataset from the CSV file into an Instances object called data. This object will hold all the data from the dataset in a format that Weka can work with.
        data.setClass(data.attribute("Species")); // Sets the class attribute for the dataset to the "Species" attribute, which is the target variable that we want to predict with our decision tree model. This tells Weka that the "Species" attribute is the one we want to classify based on the other attributes in the dataset.
    }

    // Builds the J48 decision tree. J48 was chosen because it is a well-known decision tree algorithm that is easy to understand and interpret, making it suitable for a demonstration of the Weka library rather than an exploration of data science concepts.
    private void buildModel() throws Exception {
        tree = new J48(); // Creates a new J48 object, which is the decision tree classifier that we will use to build our model. 
        tree.buildClassifier(data); // This method will analyze the dataset and create a decision tree model that can be used to classify new instances based on the attributes in the dataset.
    }

    // Evaluate with 10-fold cross-validation. 10-fold cross-validation was chosen because it is a common and relatively simple method for evaluating the performance of predictive analystics. 
    private void evaluateModel() throws Exception {
        evaluation = new Evaluation(data); // Creates a new Evaluation object, that will be used to evaluate the performance of the decision tree model.
        evaluation.crossValidateModel(tree, data, 10, new Random(135798642)); // Runs the evaluation.
    }

    // Print the results
    private void printResults() throws Exception {
        System.out.println(); // Print a blank line for readability.
        System.out.println("=== Palmer Penguins: J48 Decision Tree Classifier ==="); // Prints a header for the results.
        System.out.println();
        System.out.println("Dataset summary:"); // Prints a subheader for the dataset summary and below prints some basic information about the dataset. This allows a user to easily reference the dataset summary and conduct a basic sanity check if they know anything about the dataset.
        System.out.println("Total Penguins: " + data.numInstances()); 
        System.out.println("Total Number of Penguin Attributes: " + data.numAttributes()); 
        System.out.println("Attribute to Predict: " + data.classAttribute().name());
        System.out.println(); //print a blank line for readability.

        System.out.println("=== Evaluation Summary ==="); // Prints a subheader for the evaluation summary.
        System.out.println(evaluation.toSummaryString()); // This method of the evaluation class generates a summary string of the evaluation results, which includes the metrics mentioned above.

        System.out.println(); // Print a blank line for readability.
        System.out.println(evaluation.toClassDetailsString()); // This method of the evaluation class generates a string that contains detailed accuracy metrics for each class in the dataset. This allows for a more in-depth analysis of the performance of the model for each class.

        System.out.println(); // Print a blank line for readability.
        System.out.println(evaluation.toMatrixString()); // This method of the evaluation class generates a confusion matrix, which shows the number of instances that were classified correctly and incorrectly for each class. This provides insight into the types of errors the model is making.

        System.out.println("=== Decision Tree Model ==="); // Prints a subheader for the decision tree model.
        System.out.println(tree); // This will print the structure of the decision tree model to the terminal, showing the various splits based on the attributes of the penguins and the predicted species at the leaf nodes. This allows for an understanding of how the model is making its predictions based on the attributes in the dataset.
    }

    public static void main(String[] args) {
        PenguinClassifier classifier = new PenguinClassifier(); // Creates a new instance of the PenguinClassifier class, which will be used to run the program.
        try { // Calls the run method of the classifier object, which will execute all the steps of loading the data, building the model, evaluating it, and printing the results. This is wrapped in a try-catch block to handle any exceptions that may occur during these processes, such as issues with loading the dataset or building the model.
            classifier.run();
        } catch (Exception e) {
            e.printStackTrace(); // If an exception occurs, it will print the stack trace to the terminal, providing information about what went wrong during the execution of the program. This is useful for debugging and understanding any issues that may arise.
        }
    }
}