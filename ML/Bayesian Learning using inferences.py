P_Pass = 0.6
P_Fail = 0.4
P_Study_Pass = 0.8
P_Study_Fail = 0.3
P_Study = (P_Study_Pass * P_Pass) + (P_Study_Fail * P_Fail)
P_Pass_Study = (P_Study_Pass * P_Pass) / P_Study
P_Fail_Study = (P_Study_Fail * P_Fail) / P_Study
print("Bayesian Learning using Inferences")
print("Probability of Passing:", round(P_Pass_Study, 2))
print("Probability of Failing:", round(P_Fail_Study, 2))
if P_Pass_Study > P_Fail_Study:
    print("Prediction: Student is likely to PASS")
else:
    print("Prediction: Student is likely to FAIL")