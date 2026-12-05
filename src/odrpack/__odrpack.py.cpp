#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <array>
#include <exception>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>

#include "odrpack/odrpack.h"

namespace nb = nanobind;
using namespace nanobind::literals;

/*
A container used to pass around the model function and its jacobians without creating a closure.
*/
struct Context {
    nb::callable fcn_f;
    nb::callable fcn_fjacb;
    nb::callable fcn_fjacd;
    nb::object odr_stop;
    std::exception_ptr error;
};

class FortranFile {
public:
    FortranFile(const std::optional<std::string> &path, const std::string &kind)
        : kind_(kind) {
        if (!path) return;

        int ierr = 1;
        unit_ = 0;
        open_file(path->c_str(), &unit_, &ierr);
        if (ierr != 0) {
            throw std::runtime_error("Error opening " + kind_ + " file.");
        }
        owned_ = true;
    }

    FortranFile(const FortranFile &) = delete;
    FortranFile &operator=(const FortranFile &) = delete;

    ~FortranFile() {
        if (owned_) {
            int ierr = 0;
            close_file(&unit_, &ierr);
        }
    }

    int unit_or_stdout() const {
        return unit_;
    }

    void close_checked() {
        if (!owned_) return;

        int ierr = 0;
        close_file(&unit_, &ierr);
        if (ierr != 0) {
            throw std::runtime_error("Error closing " + kind_ + " file.");
        }
        owned_ = false;
    }

private:
    int unit_ = 6;
    bool owned_ = false;
    std::string kind_;
};

/*
Callback function invoked from `odrpack` to evaluate the model function and, optionally, its
Jacobians. The actual python functions are stored in the `Context` struct, which is passed
through the void pointer argument `data`. This is used to call the appropriate functions
without creating closures.

Exceptions must never propagate out of this function: it is called from Fortran, and unwinding
a C++ exception through Fortran frames is not guaranteed to work. Therefore:
- `OdrStop` (or a subclass): the regression is stopped gracefully (`istop = 1`) and a solution
  is returned.
- Any other exception (Python or C++): it is stored in the context, the regression is aborted
  (`istop = -1`) and the exception is rethrown by the caller after the Fortran routine has
  returned normally.
 */
void fcn(const int *n_ptr, const int *m_ptr, const int *q_ptr, const int *npar_ptr, const int *ldifx_ptr,
         const double beta[], const double xplusd[], const int ifixb[], const int ifixx[],
         const int *ideval_ptr, double f[], double fjacb[], double fjacd[], int *istop,
         void *data) {
    // Dereference/cast scalar inputs
    auto n = static_cast<size_t>(*n_ptr);
    auto m = static_cast<size_t>(*m_ptr);
    auto q = static_cast<size_t>(*q_ptr);
    auto npar = static_cast<size_t>(*npar_ptr);
    auto ideval = *ideval_ptr;

    // Create NumPy arrays that wrap the input C-style arrays, without copying the data
    nb::ndarray<const double, nb::numpy> beta_ndarray(beta, {npar});
    nb::ndarray<const double, nb::numpy> xplusd_ndarray(
        xplusd,
        (m == 1) ? std::initializer_list<size_t>{n} : std::initializer_list<size_t>{m, n});

    // Retrieve the model context
    auto *context = static_cast<Context *>(data);

    // A previous callback already failed: do not call back into Python, just keep aborting.
    if (context->error) {
        *istop = -1;
        return;
    }

    *istop = 0;
    try {
        // Evaluate model function
        if (ideval % 10 > 0) {
            auto f_pyobject = context->fcn_f(xplusd_ndarray, beta_ndarray);
            auto f_ndarray = nb::cast<nb::ndarray<const double, nb::c_contig>>(f_pyobject);
            std::copy_n(f_ndarray.data(), q * n, f);
        }

        // Model partial derivatives wrt `beta`
        if ((ideval / 10) % 10 != 0) {
            auto fjacb_pyobject = context->fcn_fjacb(xplusd_ndarray, beta_ndarray);
            auto fjacb_ndarray = nb::cast<nb::ndarray<const double, nb::c_contig>>(fjacb_pyobject);
            std::copy_n(fjacb_ndarray.data(), q * npar * n, fjacb);
        }

        // Model partial derivatives wrt `delta`
        if ((ideval / 100) % 10 != 0) {
            auto fjacd_pyobject = context->fcn_fjacd(xplusd_ndarray, beta_ndarray);
            auto fjacd_ndarray = nb::cast<nb::ndarray<const double, nb::c_contig>>(fjacd_pyobject);
            std::copy_n(fjacd_ndarray.data(), q * m * n, fjacd);
        }

    } catch (const nb::python_error &e) {
        if (e.matches(context->odr_stop)) {
            // `OdrStop` (or a subclass) raised by the user: stop gracefully
            std::cerr << e.what() << std::endl;
            *istop = 1;
        } else {
            context->error = std::current_exception();
            *istop = -1;
        }
    } catch (...) {
        // Any other exception
        context->error = std::current_exception();
        *istop = -1;
    }
};

/*
Wrapper for the C-interface of the Fortran ODR routine. This wrapper is intentionally very
thin, with all argument checks and array dimension calculations delegated to the companion
Python caller, which serves as the entry point for all function calls.

Some arguments have a default value of `nullptr` — this is by design, as the Fortran code
automatically interprets `nullptr` as an absent optional argument. This approach avoids the
redundant definition of default values in multiple places.
*/
int odr_wrapper(
    int n,
    int m,
    int q,
    int npar,
    int ldwe,
    int ld2we,
    int ldwd,
    int ld2wd,
    int ldifx,
    int ldstpd,
    int ldscld,
    const nb::callable fcn_f,
    const nb::callable fcn_fjacb,
    const nb::callable fcn_fjacd,
    nb::ndarray<double, nb::c_contig> beta,
    nb::ndarray<const double, nb::c_contig> y,
    nb::ndarray<const double, nb::c_contig> x,
    nb::ndarray<double, nb::c_contig> delta,
    std::optional<nb::ndarray<const double, nb::c_contig>> we,
    std::optional<nb::ndarray<const double, nb::c_contig>> wd,
    std::optional<nb::ndarray<const int, nb::c_contig>> ifixb,
    std::optional<nb::ndarray<const int, nb::c_contig>> ifixx,
    std::optional<nb::ndarray<const double, nb::c_contig>> stpb,
    std::optional<nb::ndarray<const double, nb::c_contig>> stpd,
    std::optional<nb::ndarray<const double, nb::c_contig>> sclb,
    std::optional<nb::ndarray<const double, nb::c_contig>> scld,
    std::optional<nb::ndarray<const double, nb::c_contig>> lower,
    std::optional<nb::ndarray<const double, nb::c_contig>> upper,
    std::optional<nb::ndarray<double, nb::c_contig>> rwork,
    std::optional<nb::ndarray<int, nb::c_contig>> iwork,
    std::optional<int> job,
    std::optional<int> ndigit,
    std::optional<double> taufac,
    std::optional<double> sstol,
    std::optional<double> partol,
    std::optional<int> maxit,
    std::optional<int> iprint,
    std::optional<std::string> errfile,
    std::optional<std::string> rptfile)

{
    // Create pointers to the NumPy arrays and scalar arguments
    // All input arrays are guaranteed to be contiguous and correctly shaped, allowing direct
    // pointer assignment without additional checks
    auto y_ptr = y.data();
    auto x_ptr = x.data();
    auto beta_ptr = beta.data();
    auto delta_ptr = delta.data();

    auto we_ptr = we ? we.value().data() : nullptr;
    auto wd_ptr = wd ? wd.value().data() : nullptr;
    auto ifixb_ptr = ifixb ? ifixb.value().data() : nullptr;
    auto ifixx_ptr = ifixx ? ifixx.value().data() : nullptr;

    auto stpb_ptr = stpb ? stpb.value().data() : nullptr;
    auto stpd_ptr = stpd ? stpd.value().data() : nullptr;
    auto sclb_ptr = sclb ? sclb.value().data() : nullptr;
    auto scld_ptr = scld ? scld.value().data() : nullptr;

    auto lower_ptr = lower ? lower.value().data() : nullptr;
    auto upper_ptr = upper ? upper.value().data() : nullptr;

    auto rwork_ptr = rwork ? rwork.value().data() : nullptr;
    auto iwork_ptr = iwork ? iwork.value().data() : nullptr;

    auto job_ptr = job ? &job.value() : nullptr;
    auto ndigit_ptr = ndigit ? &ndigit.value() : nullptr;
    auto taufac_ptr = taufac ? &taufac.value() : nullptr;
    auto sstol_ptr = sstol ? &sstol.value() : nullptr;
    auto partol_ptr = partol ? &partol.value() : nullptr;
    auto maxit_ptr = maxit ? &maxit.value() : nullptr;
    auto iprint_ptr = iprint ? &iprint.value() : nullptr;

    int lrwork = 1;
    int liwork = 1;
    if (rwork) lrwork = rwork.value().size();
    if (iwork) liwork = iwork.value().size();

    // Define the context for the user-supplied model function and its Jacobians
    nb::object odr_stop = nb::module_::import_("odrpack.exceptions").attr("OdrStop");
    Context context = {fcn_f, fcn_fjacb, fcn_fjacd, odr_stop};

    // Open files. Successful opens are closed even if a later open throws.
    const bool shared_file = rptfile && errfile && *rptfile == *errfile;
    FortranFile report_file(rptfile, "report");
    FortranFile error_file(shared_file ? std::optional<std::string>{} : errfile, "error");
    int lunrpt = report_file.unit_or_stdout();
    int lunerr = shared_file ? lunrpt : error_file.unit_or_stdout();

    // Call the C function
    int info = -1;
    odr_long_c(
        fcn, static_cast<void *>(&context),
        &n, &m, &q, &npar, &ldwe, &ld2we, &ldwd, &ld2wd, &ldifx,
        &ldstpd, &ldscld, &lrwork, &liwork, beta_ptr, y_ptr, x_ptr, we_ptr,
        wd_ptr, ifixb_ptr, ifixx_ptr, stpb_ptr, stpd_ptr, sclb_ptr,
        scld_ptr, delta_ptr, lower_ptr, upper_ptr, rwork_ptr, iwork_ptr,
        job_ptr, ndigit_ptr, taufac_ptr, sstol_ptr, partol_ptr, maxit_ptr,
        iprint_ptr, &lunerr, &lunrpt, &info);

    // Close files
    report_file.close_checked();
    error_file.close_checked();

    // Rethrow the exception (if any) that aborted the regression in a callback. 
    // This is done only now, after the Fortran routine has returned normally and the files
    // have been closed.
    if (context.error) std::rethrow_exception(context.error);

    return info;
}

NB_MODULE(__odrpack, m) {
    m.def("odr", &odr_wrapper,
          R"doc(
C++ wrapper for the Orthogonal Distance Regression (ODR) routine.

Parameters
----------
n : int
    Number of observations.
m : int
    Number of columns in the independent variable data.
q : int
    Number of responses per observation.
npar : int
    Number of function parameters.
ldwe : int
    Leading dimension of the `we` array, must be in `{1, n}`.
ld2we : int
    Second dimension of the `we` array, must be in `{1, q}`.
ldwd : int
    Leading dimension of the `wd` array, must be in `{1, n}`.
ld2wd : int
    Second dimension of the `wd` array, must be in `{1, m}`.
ldifx : int
    Leading dimension of the `ifixx` array, must be in `{1, n}`.
ldstpd : int
    Leading dimension of the `stpd` array, must be in `{1, n}`.
ldscld : int
    Leading dimension of the `scld` array, must be in `{1, n}`.
f : Callable
    User-supplied function for evaluating the model, `f(x, beta)`.
fjacb : Callable
    User-supplied function for evaluating the Jacobian w.r.t. `beta`,
    `fjacb(x, beta)`.
fjacd : Callable
    User-supplied function for evaluating the Jacobian w.r.t. `delta`,
    `fjacd(x, beta)`.
beta : np.ndarray[float64]
    Array of function parameters with shape `(npar)`.
y : np.ndarray[float64]
    Dependent variables with shape `(q, n)`. Ignored for implicit models.
x : np.ndarray[float64]
    Explanatory variables with shape `(m, n)`.
delta : np.ndarray[float64]
    Initial errors in `x` data with shape `(m, n)`.
we : np.ndarray[float64], optional
    Weights for `epsilon` with shape `(q, ld2we, ldwe)`. Default is None.
wd : np.ndarray[float64], optional
    Weights for `delta` with shape `(m, ld2wd, ldwd)`. Default is None.
ifixb : np.ndarray[int32], optional
    Indicates fixed elements of `beta`. Default is None.
ifixx : np.ndarray[int32], optional
    Indicates fixed elements of `x`. Default is None.
stpb : np.ndarray[float64], optional
    Relative steps for finite difference derivatives w.r.t. `beta`. Default is None.
stpd : np.ndarray[float64], optional
    Relative steps for finite difference derivatives w.r.t. `delta`. Default is None.
sclb : np.ndarray[float64], optional
    Scaling values for `beta`. Default is None.
scld : np.ndarray[float64], optional
    Scaling values for `delta`. Default is None.
lower : np.ndarray[float64], optional
    Lower bounds for `beta`. Default is None.
upper : np.ndarray[float64], optional
    Upper bounds for `beta`. Default is None.
rwork : np.ndarray[float64], optional
    Real work space. Default is None.
iwork : np.ndarray[int32], optional
    Integer work space. Default is None.
job : int, optional
    Controls initialization and computational method. Default is None.
ndigit : int, optional
    Number of accurate digits in function results. Default is None.
taufac : float, optional
    Factor for initial trust region diameter. Default is None.
sstol : float, optional
    Sum-of-squares convergence tolerance. Default is None.
partol : float, optional
    Parameter convergence tolerance. Default is None.
maxit : int, optional
    Maximum number of iterations. Default is None.
iprint : int, optional
    Print control variable. Default is None.
errfile : str, optional
    Filename to use for error messages. Default is None.
rptfile : str, optional
    Filename to use for computation reports. Default is None.

Returns
-------
info : int
    Reason for stopping.

Notes
-----
- Ensure all array dimensions and functions are consistent with the provided arguments.
- Input arrays will automatically be made contiguous and cast to the correct type if necessary.
    )doc",
          nb::arg("n"), nb::arg("m"), nb::arg("q"), nb::arg("npar"),
          nb::arg("ldwe"), nb::arg("ld2we"), nb::arg("ldwd"), nb::arg("ld2wd"),
          nb::arg("ldifx"), nb::arg("ldstpd"), nb::arg("ldscld"),
          nb::arg("f"),
          nb::arg("fjacb"),
          nb::arg("fjacd"),
          nb::arg("beta"),
          nb::arg("y"),
          nb::arg("x"),
          nb::arg("delta"),
          nb::arg("we").none() = nullptr,
          nb::arg("wd").none() = nullptr,
          nb::arg("ifixb").none() = nullptr,
          nb::arg("ifixx").none() = nullptr,
          nb::arg("stpb").none() = nullptr,
          nb::arg("stpd").none() = nullptr,
          nb::arg("sclb").none() = nullptr,
          nb::arg("scld").none() = nullptr,
          nb::arg("lower").none() = nullptr,
          nb::arg("upper").none() = nullptr,
          nb::arg("rwork").none() = nullptr,
          nb::arg("iwork").none() = nullptr,
          nb::arg("job").none() = nullptr,
          nb::arg("ndigit").none() = nullptr,
          nb::arg("taufac").none() = nullptr,
          nb::arg("sstol").none() = nullptr,
          nb::arg("partol").none() = nullptr,
          nb::arg("maxit").none() = nullptr,
          nb::arg("iprint").none() = nullptr,
          nb::arg("errfile").none() = nullptr,
          nb::arg("rptfile").none() = nullptr);

    // Calculate the dimensions of the workspace arrays
    m.def(
        "workspace_dimensions",
        [](int n, int m, int q, int npar, bool isodr) {
            int lrwork = 0;
            int liwork = 0;
            workspace_dimensions_c(&n, &m, &q, &npar, &isodr, &lrwork, &liwork);
            return nb::make_tuple(lrwork, liwork);
        },
        R"doc(
Calculate the dimensions of the workspace arrays.

Parameters
----------
n : int
    Number of observations.
m : int
    Number of columns of data in the explanatory variable.
q : int
    Number of responses per observation.
npar : int
    Number of function parameters.
isodr : bool
    Variable designating whether the solution is by ODR (`True`) or by OLS (`False`).

Returns
-------
tuple[int, int]
    A tuple containing the lengths of the work arrays (`lrwork`, `liwork`).
)doc",
        nb::arg("n"), nb::arg("m"), nb::arg("q"), nb::arg("npar"),
        nb::arg("isodr"));

    // Get storage locations within the integer work space
    m.def(
        "loc_iwork",
        [](int m, int q, int npar) {
            iworkidx_t iwi = {};
            loc_iwork_c(&m, &q, &npar, &iwi);
            std::map<std::string, int> result;
            result["msgb"] = iwi.msgb;
            result["msgd"] = iwi.msgd;
            result["ifix2"] = iwi.ifix2;
            result["istop"] = iwi.istop;
            result["nnzw"] = iwi.nnzw;
            result["npp"] = iwi.npp;
            result["idf"] = iwi.idf;
            result["job"] = iwi.job;
            result["iprint"] = iwi.iprint;
            result["lunerr"] = iwi.lunerr;
            result["lunrpt"] = iwi.lunrpt;
            result["nrow"] = iwi.nrow;
            result["ntol"] = iwi.ntol;
            result["neta"] = iwi.neta;
            result["maxit"] = iwi.maxit;
            result["niter"] = iwi.niter;
            result["nfev"] = iwi.nfev;
            result["njev"] = iwi.njev;
            result["int2"] = iwi.int2;
            result["irank"] = iwi.irank;
            result["ldtt"] = iwi.ldtt;
            result["bound"] = iwi.bound;
            result["liwkmin"] = iwi.liwkmin;
            return result;
        },
        R"doc(
Get storage locations within the integer work space.

Parameters
----------
m : int
    Number of columns of data in the explanatory variable.
q : int
    Number of responses per observation.
npar : int
    Number of function parameters.

Returns
-------
dict[str, int]
    A dictionary containing the 0-based indexes of the integer work array.
)doc",
        nb::arg("m"), nb::arg("q"), nb::arg("npar"));

    // Get storage locations within the real work space
    m.def(
        "loc_rwork",
        [](int n, int m, int q, int npar, int ldwe, int ld2we, bool isodr) {
            rworkidx_t rwi = {};
            loc_rwork_c(&n, &m, &q, &npar, &ldwe, &ld2we, &isodr, &rwi);
            std::map<std::string, int> result;
            result["delta"] = rwi.delta;
            result["eps"] = rwi.eps;
            result["xplusd"] = rwi.xplusd;
            result["fn"] = rwi.fn;
            result["sd"] = rwi.sd;
            result["vcv"] = rwi.vcv;
            result["rvar"] = rwi.rvar;
            result["wss"] = rwi.wss;
            result["wssdel"] = rwi.wssdel;
            result["wsseps"] = rwi.wsseps;
            result["rcond"] = rwi.rcond;
            result["eta"] = rwi.eta;
            result["olmavg"] = rwi.olmavg;
            result["tau"] = rwi.tau;
            result["alpha"] = rwi.alpha;
            result["actrs"] = rwi.actrs;
            result["pnorm"] = rwi.pnorm;
            result["rnorms"] = rwi.rnorms;
            result["prers"] = rwi.prers;
            result["partol"] = rwi.partol;
            result["sstol"] = rwi.sstol;
            result["taufac"] = rwi.taufac;
            result["epsmac"] = rwi.epsmac;
            result["beta0"] = rwi.beta0;
            result["betac"] = rwi.betac;
            result["betas"] = rwi.betas;
            result["betan"] = rwi.betan;
            result["s"] = rwi.s;
            result["ss"] = rwi.ss;
            result["ssf"] = rwi.ssf;
            result["qraux"] = rwi.qraux;
            result["u"] = rwi.u;
            result["fs"] = rwi.fs;
            result["fjacb"] = rwi.fjacb;
            result["we1"] = rwi.we1;
            result["diff"] = rwi.diff;
            result["deltas"] = rwi.deltas;
            result["deltan"] = rwi.deltan;
            result["t"] = rwi.t;
            result["tt"] = rwi.tt;
            result["omega"] = rwi.omega;
            result["fjacd"] = rwi.fjacd;
            result["wrk1"] = rwi.wrk1;
            result["wrk2"] = rwi.wrk2;
            result["wrk3"] = rwi.wrk3;
            result["wrk4"] = rwi.wrk4;
            result["wrk5"] = rwi.wrk5;
            result["wrk6"] = rwi.wrk6;
            result["wrk7"] = rwi.wrk7;
            result["lower"] = rwi.lower;
            result["upper"] = rwi.upper;
            result["lrwkmin"] = rwi.lrwkmin;
            return result;
        },
        R"doc(
Get storage locations within the real work space.

Parameters
----------
n : int
    Number of observations.
m : int
    Number of columns of data in the explanatory variable.
q : int
    Number of responses per observation.
npar : int
    Number of function parameters.
ldwe : int
    Leading dimension of the `we` array.
ld2we : int
    Second dimension of the `we` array.
isodr : bool
    Indicates whether the solution is by ODR (True) or by OLS (False).

Returns
-------
dict[str, int]
    A dictionary containing the 0-based indexes of the real work array.
    )doc",
        nb::arg("n"), nb::arg("m"), nb::arg("q"), nb::arg("npar"),
        nb::arg("ldwe"), nb::arg("ld2we"), nb::arg("isodr"));

    // Get a message corresponding to a given info code
    m.def(
        "stop_message",
        [](int info) {
            std::array<char, 256> message;
            stop_message_c(info, message.size(), message.data());
            return std::string(message.data());
        },
        R"doc(
    Get a message corresponding to a given info code.

    Parameters
    ----------
    info : int
        Integer code designating why the computations were stopped.

    Returns
    -------
    str
        The message string corresponding to the given info code.
    )doc",
        nb::arg("info"));
}