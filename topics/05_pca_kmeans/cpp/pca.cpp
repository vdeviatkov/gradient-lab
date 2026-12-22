#include "ml_scratch/pca.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>

// LAPACK's symmetric divide-and-conquer eigensolver, Fortran calling convention: every argument by
// pointer, LP64 32-bit integers, and the hidden lengths of the two character arguments last. The
// prototype is declared here rather than taken from a vendor header (Accelerate, OpenBLAS, MKL,
// and reference LAPACK each ship a different one); the symbol is the same in all of them.
extern "C" void dsyevd_(const char* jobz, const char* uplo, const int* n, double* a, const int* lda,
                        double* w, double* work, const int* lwork, int* iwork, const int* liwork,
                        int* info, std::size_t jobz_length, std::size_t uplo_length);

namespace ml_scratch {
namespace {

std::size_t validate_symmetric_matrix(const FeatureMatrix& matrix) {
    const std::size_t size = validate_feature_matrix(matrix);
    if (matrix.size() != size) {
        throw std::invalid_argument("matrix must be square");
    }
    for (std::size_t row = 0; row < size; ++row) {
        for (std::size_t column = row + 1; column < size; ++column) {
            const double difference = std::abs(matrix[row][column] - matrix[column][row]);
            const double scale =
                std::max({1.0, std::abs(matrix[row][column]), std::abs(matrix[column][row])});
            if (difference > 1e-9 * scale) {
                throw std::invalid_argument("matrix must be symmetric");
            }
        }
    }
    return size;
}

// Flips each eigenvector so that its largest-magnitude entry is positive. Eigenvectors are only
// defined up to sign, so without this convention repeated runs could report mirrored components.
void normalize_signs(FeatureMatrix& eigenvectors) {
    for (auto& vector : eigenvectors) {
        std::size_t dominant = 0;
        for (std::size_t index = 1; index < vector.size(); ++index) {
            if (std::abs(vector[index]) > std::abs(vector[dominant])) {
                dominant = index;
            }
        }
        if (vector[dominant] < 0.0) {
            for (double& value : vector) {
                value = -value;
            }
        }
    }
}

} // namespace

FeatureMatrix covariance_matrix(const FeatureMatrix& data) {
    const std::size_t feature_count = validate_feature_matrix(data);
    if (data.size() < 2) {
        throw std::invalid_argument("covariance requires at least two samples");
    }

    const std::vector<double> means = column_means(data);
    FeatureMatrix covariance(feature_count, std::vector<double>(feature_count, 0.0));
    for (const auto& sample : data) {
        for (std::size_t row = 0; row < feature_count; ++row) {
            const double centered_row = sample[row] - means[row];
            for (std::size_t column = row; column < feature_count; ++column) {
                covariance[row][column] += centered_row * (sample[column] - means[column]);
            }
        }
    }

    const double inverse_degrees_of_freedom = 1.0 / static_cast<double>(data.size() - 1);
    for (std::size_t row = 0; row < feature_count; ++row) {
        for (std::size_t column = row; column < feature_count; ++column) {
            covariance[row][column] *= inverse_degrees_of_freedom;
            covariance[column][row] = covariance[row][column];
        }
    }
    return covariance;
}

SymmetricEigenDecomposition symmetric_eigen_decomposition(const FeatureMatrix& matrix) {
    const std::size_t size = validate_symmetric_matrix(matrix);
    if (size > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("matrix is too large for 32-bit LAPACK indices");
    }

    // LAPACK reads column-major storage. Within the symmetry tolerance the symmetric part is
    // decomposed, and a symmetric matrix is its own transpose, so the layout question disappears.
    const int order = static_cast<int>(size);
    std::vector<double> storage(size * size);
    for (std::size_t row = 0; row < size; ++row) {
        for (std::size_t column = 0; column < size; ++column) {
            storage[column * size + row] = 0.5 * matrix[row][column] + 0.5 * matrix[column][row];
        }
    }

    // A first call with lwork = liwork = -1 only reports the workspace sizes dsyevd needs.
    const char jobz = 'V';
    const char uplo = 'L';
    std::vector<double> eigenvalues(size);
    double work_size = 0.0;
    int iwork_size = 0;
    int query = -1;
    int info = 0;
    dsyevd_(&jobz, &uplo, &order, storage.data(), &order, eigenvalues.data(), &work_size, &query,
            &iwork_size, &query, &info, 1, 1);
    if (info != 0) {
        throw std::runtime_error("LAPACK dsyevd workspace query failed");
    }
    const int lwork = static_cast<int>(work_size);
    const int liwork = iwork_size;
    std::vector<double> work(static_cast<std::size_t>(std::max(lwork, 1)));
    std::vector<int> iwork(static_cast<std::size_t>(std::max(liwork, 1)));
    dsyevd_(&jobz, &uplo, &order, storage.data(), &order, eigenvalues.data(), work.data(), &lwork,
            iwork.data(), &liwork, &info, 1, 1);
    if (info != 0) {
        throw std::runtime_error("LAPACK dsyevd did not converge");
    }
    for (std::size_t index = 0; index < size; ++index) {
        if (!std::isfinite(eigenvalues[index])) {
            throw std::overflow_error("eigendecomposition overflowed; rescale the matrix");
        }
    }

    // dsyevd returns ascending eigenvalues; a stable sort keeps its order for ties.
    std::vector<std::size_t> indices(size);
    std::iota(indices.begin(), indices.end(), 0);
    std::stable_sort(indices.begin(), indices.end(),
                     [&eigenvalues](const std::size_t left, const std::size_t right) {
                         return eigenvalues[left] > eigenvalues[right];
                     });

    SymmetricEigenDecomposition decomposition;
    decomposition.eigenvalues.reserve(size);
    decomposition.eigenvectors.reserve(size);
    for (const std::size_t index : indices) {
        decomposition.eigenvalues.push_back(eigenvalues[index]);
        // Column `index` of the column-major result is the eigenvector.
        decomposition.eigenvectors.emplace_back(
            storage.begin() + static_cast<std::ptrdiff_t>(index * size),
            storage.begin() + static_cast<std::ptrdiff_t>((index + 1) * size));
    }
    normalize_signs(decomposition.eigenvectors);
    return decomposition;
}

PrincipalComponentAnalysis::PrincipalComponentAnalysis(const std::size_t component_count)
    : component_count_(component_count) {
    if (component_count == 0) {
        throw std::invalid_argument("component_count must be positive");
    }
}

void PrincipalComponentAnalysis::require_fitted() const {
    if (!fitted()) {
        throw std::logic_error("the model must be fitted first");
    }
}

void PrincipalComponentAnalysis::fit(const FeatureMatrix& data) {
    const std::size_t features = validate_feature_matrix(data);
    if (component_count_ > features) {
        throw std::invalid_argument("component_count must not exceed the feature count");
    }

    const FeatureMatrix covariance = covariance_matrix(data);
    const SymmetricEigenDecomposition decomposition = symmetric_eigen_decomposition(covariance);

    mean_ = column_means(data);
    components_.assign(decomposition.eigenvectors.begin(),
                       decomposition.eigenvectors.begin() +
                           static_cast<std::ptrdiff_t>(component_count_));
    explained_variance_.assign(decomposition.eigenvalues.begin(),
                               decomposition.eigenvalues.begin() +
                                   static_cast<std::ptrdiff_t>(component_count_));
    // Rounding can leave a tiny negative eigenvalue on a rank-deficient covariance matrix.
    for (double& variance : explained_variance_) {
        variance = std::max(variance, 0.0);
    }

    total_variance_ = 0.0;
    for (const double eigenvalue : decomposition.eigenvalues) {
        total_variance_ += std::max(eigenvalue, 0.0);
    }
    explained_variance_ratio_.assign(component_count_, 0.0);
    if (total_variance_ > 0.0) {
        for (std::size_t component = 0; component < component_count_; ++component) {
            explained_variance_ratio_[component] = explained_variance_[component] / total_variance_;
        }
    }
}

std::vector<double> PrincipalComponentAnalysis::transform(const std::vector<double>& sample) const {
    require_fitted();
    if (sample.size() != feature_count()) {
        throw std::invalid_argument("feature count does not match the fitted model");
    }

    std::vector<double> projection(component_count_, 0.0);
    for (std::size_t component = 0; component < component_count_; ++component) {
        double coordinate = 0.0;
        for (std::size_t feature = 0; feature < feature_count(); ++feature) {
            if (!std::isfinite(sample[feature])) {
                throw std::invalid_argument("features must be finite");
            }
            coordinate += components_[component][feature] * (sample[feature] - mean_[feature]);
        }
        projection[component] = coordinate;
    }
    return projection;
}

FeatureMatrix PrincipalComponentAnalysis::transform(const FeatureMatrix& data) const {
    require_fitted();
    static_cast<void>(validate_feature_matrix(data));
    FeatureMatrix projections;
    projections.reserve(data.size());
    for (const auto& sample : data) {
        projections.push_back(transform(sample));
    }
    return projections;
}

std::vector<double>
PrincipalComponentAnalysis::inverse_transform(const std::vector<double>& projection) const {
    require_fitted();
    if (projection.size() != component_count_) {
        throw std::invalid_argument("projection size does not match the component count");
    }

    std::vector<double> reconstruction = mean_;
    for (std::size_t component = 0; component < component_count_; ++component) {
        if (!std::isfinite(projection[component])) {
            throw std::invalid_argument("projection values must be finite");
        }
        for (std::size_t feature = 0; feature < feature_count(); ++feature) {
            reconstruction[feature] += projection[component] * components_[component][feature];
        }
    }
    return reconstruction;
}

} // namespace ml_scratch
