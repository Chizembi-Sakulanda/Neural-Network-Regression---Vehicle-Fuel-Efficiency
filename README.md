# Vehicle Fuel Consumption and Emissions MLP Regression Predictive Model
## Introduction
This exercise is a regression predictive model and is an altered version of an example I conducted during a data science short course. This project investigates the use of a multilayer perceptron (MLP) neural network to predict combined vehicle fuel consumption based on engine size, number of cylinders, transmission type, fuel type and vehicle class. Additional exploratory analysis examines differences in average CO₂ emissions across vehicle classes and fuel types. 

Beyond displaying the techniques required to run an MLP model, the two goals of this exercise were to evaluate the effect of:

1)	 Including duplicates in a dataset has on the model’s predictive capabilities

2)	Changing the MLP architecture 

The data for this example was extracted from Kaggle. The web page specifies that this data is used under the specified Apache 2.0 license. Its use in this activity is solely for academic purposes, and no commercial gain has been derived from its use. 

## Discussion
### Pre-Treatment
The data used for this investigation has 7385  listed observations and 12 columns. The data set features several categorical variables. These variables are “Make”, “Model”, “Vehicle Class”, “Transmission” and “Fuel Type”. Within each of these variables, there are many unique values. For Make, Model and Vehicle Class, the unique values are quite intuitive to understand. For Transmission, the unique values represent whether the transmission is automatic or manual, as well as the number of gears in the transmission. For example, AM7 represents an automated manual transmission with 7 gears. Fuel Type is also represented with unique codes: X = Regular gasoline, Z = Premium gasoline, D = Diesel, N = Natural gas, E = Ethanol. To confirm these codes, the 2014 and 2026 Canadian Fuel Consumption Guides were referred to. 

The dataset was searched for duplicate rows and missing values. No missing values were identified, but 1103 duplicate rows were found. That represents approximately 14.9% of the observations. In Notebook 1.0, the duplicate rows were kept, while in Notebook 2.0 they were removed. This was done to evaluate the effect of including duplicate rows 

The data used for the model was split into training and testing data using the conventional 75-25 ratio. 
## Results Analysis
### Notebook 1.0
The metrics selected to measure the performance of this model were R2, mean absolute error and mean squared error. 

The baseline performance of this model was:

| Metric| Final performance | 
| :--- | :--- |
|R2	| 0.9074	| 
|Mean absolute error | 0.6578	| 
|Mean squared error | 0.7683| 

The model was regularised with L2 regularisation, including a 3-fold cross-validation; the optimal alpha value was found to be 0.22313, and this corresponded with the lowest cross-validation mean squared error of 0.847433. 

The final model test, which included the optimal alpha value, produced a 2.36% improvement when evaluated by the mean squared error.

| Metric| Final performance |  % Change |
| :--- | :--- | :--- |
|R2	| 0.9096	| +0.24|
|Mean absolute error | 0.6469	| -1.66|
|Mean squared error | 0.7502| -2.36|

In addition to measuring the effect of regularisation using the metrics, the effect of regularisation was also measured by determining the effect it had on the model convergence rate. Both models reach convergence at 309 iterations. Training loss difference of 5.43%. 

The median vehicle is represented as follows:

| | Engine size (L)|  Cylinders | Fuel Type	| Vehicle Class| Transmission|
| :--- | :--- | :--- | :--- | :--- | :--- |
|0 | 3.0	| 6.0| X – regular gasoline| SUV-Small| AS6 – Automated with select shift 6 gear|

The Fuel Consumption vs Engine Size (L) plot and Fuel Consumption vs Cylinders plots show that a larger engine, both in terms of volumetric size and number of cylinders, is directly correlated with higher fuel consumption. The MLP Response by Fuel Type plot showed that diesel-powered cars had the lowest predicted fuel consumption, whereas ethanol-powered cars had the highest predicted fuel consumption. The MLP Response by Vehicle Class plot showed that the three best-performing vehicle classes were MID-SIZE, COMPACT  and TWO-SEATER. The three lowest-performing vehicle classes were SPECIAL PURPOSE VEHICLE, VAN-CARGO and VAN-PASSENGER. The MLP Response by Transmission plot showed that the three best-performing transmissions were AV6, AM5 and AV10. The three lowest-performing transmissions were AS10, M6 and A5. 

The average CO2 Emissions by Vehicle Class plot showed that the three highest-emitting vehicle classes were VAN-PASSENGER, VAN-CARGO and SUV-STANDARD; the former two are noticeably the highest emitting. The three lowest-emitting vehicle classes were STATION WAGON – SMALL, COMPACT and MID-SIZE. The Average CO2 Emissions by Fuel Type plot showed the highest-emitting fuel type was ethanol and the lowest-emitting fuel type was natural gas. 
### Notebook 2.0
This notebook followed the same processes as Notebook 1.0, but the 1103 duplicate rows were removed. A summary of the results is presented below.

| Metric| (5, 5) with duplicates | (5, 5) without duplicates| % Change |
| :--- | :--- | :--- | :--- |
| Baseline test MSE | 0.7683 |	0.8297	| +7.99|
| Regularised test MSE | 0.7502 |	0.8165 |	+8.84|
| Optimal alpha | 0.22313	| 0.13534	| -39.34|
| Lowest CV MSE | 0.847433	| 0.845409	| -0.24|
| Final test MAE| 0.6469	| 0.6708	| +3.69	|
| Final test R² | 0.9096	| 0.9107	| +0.12|

The optimal alpha was 0.13534, and this corresponded to a lowest cross-validation MSE of 0.845409. Using this optimal alpha, the convergence test provided a different result than for the model with duplicates. The baseline MLP reached convergence at 370 iterations, while the regularised MLP converged at 223 iterations – a 39.73% reduction. The median vehicle remained the same.  

The Fuel Consumption vs Engine Size (L) plot and Fuel Consumption vs Cylinders plots followed the same predicted positive relationships as the model with duplicates. The model predicted diesel-powered vehicles as the lowest-fuel-consuming cars, and ethanol-powered cars as the highest-fuel-consuming vehicles. The same as the model with duplicates.  The two models differed when predicting the MLP Response by Vehicle Class, specifically the three lowest-consuming vehicles. The three were TWO-SEATER, COMPACT and SUBCOMPACT. The three highest-consuming vehicles were the same as in the model with duplicates. The MLP Response by Transmission plot produced the same three lowest-consuming transmissions. The plot produced two of the three highest-consuming transmissions as seen in the model with duplicates. Instead of AS10, A7 featured in the bottom three. 

The Average CO2 Emissions by Vehicle Class and Average CO2 Emissions by Fuel Type plots replicated those in the model with duplicates. 
### Notebook 3.0
This notebook sought to investigate the impact that network architecture has on the MLP model. The same data processing steps are followed as in the prior two. However, instead of developing a baseline model with a 5,5 architecture, this model investigates 7 different configurations:  (5, 5), (10, 10), (20, 20), (50, 50),  (5, 5, 5),  (20, 20, 20),  (50, 50, 50). 

The results of this investigation are as follows:

| Neurons per layer | Two-layer CV MSE | Three-layer CV MSE | % Change |
| :--- | :--- | :--- | :--- |
| 5 | 0.867828 | 0.894198 | +3.04 |
| 20 | 0.704786 | 0.731290 | +3.76|
| 50 | 0.649539 | 0.641966 | -1.17|

The 50-neuron triple-layer produced the lowest mean squared error across cross-validation. The results suggest that network depth and width interact simultaneously. With both 5- and 20-neuron network widths, increasing the network depth alone does not improve prediction accuracy. Though improvement was seen when increasing depth for the 50-neuron network, it was marginal with only a 1.17% reduction in MSE. The marginal gain seen with the triple-layer against the double-layer was not sufficient enough to warrant its selection, especially when considering computational efficiency. This model proceeded with a (50,50) architecture. 

The results difference between the (5,5) model and the (50,50)

| Metric| (5, 5) network | ((50, 50) network| % Change |
| :--- | :--- | :--- | :--- |
| Baseline test MSE | 0.8297	| 0.5994	| -27.7|
| Regularised test MSE | 0.8165	| 0.6011	| -26.38|
| Optimal alpha | 0.13534	| 0.22313	| +64.87|
| Lowest CV MSE | 0.845409	| 0.623829	| -26.21|
| Final test MAE| 0.6708	| 0.5717	| -14.77|
| Final test R² | 0.9107	| 0.9343	| +2.59|

The convergence test between the baseline and regularised MLP with the optimal alpha parameter showed that the two models both reached convergence at 223 iterations. The same median car profile was produced in the (50, 50) model as in the (5,5) model. The (50, 50) model also produced the same predicted positive relationships in the Fuel Consumption vs Engine Size (L) and Fuel Consumption vs Cylinders plots. However, a plateau in consumption is seen between 2- and 4 L engines, one not seen in the (5, 5) model.

The (50, 50) model predicted the same order (by fuel consumption) of fuel types. The (50, 50) model produced a slightly reordered MLP Response by Vehicle Class plot. The three lowest-consuming vehicles were different to those in the (5, 5) model, now being MINICOMPACT, MID-SIZE and COMPACT, and the three highest-consuming vehicles were VAN-STANDARD, VAN-CARGO and VAN-PASSENGER. The (50, 50) model also produced slightly different results on the MLP Response by Transmission plot. The three lowest-consuming transmissions were AV10, AV8 and AV6, and the three highest-consuming transmissions were M6, AM7 and A5.  

The Average CO2 Emissions by Vehicle Class and Average CO2 Emissions by Fuel Type plots replicated those in the (5, 5) model. 
## Conclusion
This exercise provided illuminating findings on multiple fronts. It offered valuable insight into the automotive industry and the effect that vehicle characteristics have on both fuel consumption and CO2 emissions. In addition to predicting the relationship between the features and outputs, this investigation provided some insight into the effect of including/removing duplicates and changing the architecture of the MLP network.

Removing 1103 duplicate observations produced mixed effects on model performance. Although the regularised model with duplicates achieved lower test MSE and MAE values, the model without duplicates achieved a marginally lower cross-validation MSE and slightly higher R2. Following removal, the regularised test MSE increased by 8.84%, whereas cross-validation MSE decreased by 0.24%. So, the duplicate removal, which was a sizeable amount representing a 14.9% reduction in observations, did influence the model evaluation. However, observed changes cannot be attributed exclusively to duplicate removal. These differences highlight the model’s sensitivity to dataset composition. Therefore, the justification to remove duplicates is motivated by data-quality considerations and the desire to reduce potential overlap between training and testing samples. 

The effects seen from changing the network architecture were more substantive. The (50, 50) network’s baseline, regularised and cross-validation MSE scores had a reduction of approximately 26-27 %. The final test’s MAE score had a reduction of 14.77 % and a 2.59 % increase in the R2 score. These results show that increasing the network’s capacity had a greater influence on predictive performance than standard L2 regularisation on its own. 
## Bibliography
Muhammet. (2023, August 3). https://medium.com/@bayrakm/slice-and-dice-your-dataset-an-introduction-to-data-stratification-8ead309c498f. Retrieved from Medium: https://medium.com/@bayrakm/slice-and-dice-your-dataset-an-introduction-to-data-stratification-8ead309c498f

Kashyap, P. (2024, December 2). Understanding Precision, Recall, and F1 Score Metrics. Retrieved from Medium: https://medium.com/@piyushkashyap045/understanding-precision-recall-and-f1-score-metrics-ea219b908093

Natural Resources Canada's Office of Energy Efficiency . (2014). 2014 Fuel Consumption Guide. Ottowa: Natural Resources Canada's Office of Energy Efficiency .

Natural Resources Canada's Office of Energy Efficiency . (2026). 2026 Fuel Consumption Guide. Ottowa : Natural Resources Canada's Office of Energy Efficiency .

Ozturk, R. (2024). Predicting CO2 Emissions with Regression. Retrieved from Kaggle: https://www.kaggle.com/code/refiaozturk/predicting-co2-emissions-with-regression/input

