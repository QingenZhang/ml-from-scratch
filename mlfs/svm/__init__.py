"""mlfs.svm: Module 4, kernels and SVM (notes ch. 5 and 6)."""

from mlfs.svm.base import MarginClassifier, hinge_objective, kernel_function
from mlfs.svm.kernel_ridge import KernelRidge, lms_objective
from mlfs.svm.pegasos import PegasosSVM
from mlfs.svm.smo import SVC, dual_objective, take_step

__all__ = ["MarginClassifier", "hinge_objective", "kernel_function", "KernelRidge", "lms_objective",
           "PegasosSVM", "SVC", "dual_objective", "take_step"]
