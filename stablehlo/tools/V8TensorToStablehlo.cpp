#include <vector>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "stablehlo/dialect/StablehloOps.h"

using namespace mlir;

namespace {

struct V8Pattern : RewritePattern {
  explicit V8Pattern(MLIRContext *ctx)
      : RewritePattern(MatchAnyOpTypeTag{}, 1, ctx) {}

  LogicalResult matchAndRewrite(
      Operation *op, PatternRewriter &rewriter) const override {
    StringRef name = op->getName().getStringRef();

    bool reshape = name == "tensor.expand_shape" ||
                   name == "tensor.collapse_shape";
    bool transpose = name == "linalg.transpose";
    bool broadcast = name == "linalg.broadcast";

    if (!reshape && !transpose && !broadcast)
      return failure();

    if (op->getNumResults() != 1 ||
        op->getNumOperands() != (reshape ? 1u : 2u))
      return failure();

    Value input = op->getOperand(0);

    auto src = dyn_cast<RankedTensorType>(input.getType());
    auto dst = dyn_cast<RankedTensorType>(
        op->getResult(0).getType());

    if (!src || !dst ||
        !src.hasStaticShape() || !dst.hasStaticShape() ||
        src.getElementType() != dst.getElementType())
      return failure();

    StringRef target;
    StringRef attrName;
    Attribute attr;

    if (reshape) {
      if (src.getNumElements() != dst.getNumElements())
        return failure();

      target = "stablehlo.reshape";

    } else {
      // V8 only supports tensor-semantics Linalg operations
      // with a tensor.empty destination.
      Operation *init = op->getOperand(1).getDefiningOp();
      if (!init ||
          init->getName().getStringRef() != "tensor.empty")
        return failure();

      if (op->getOperand(1).getType() != dst)
        return failure();

      if (transpose) {
        auto perm = op->getAttrOfType<DenseI64ArrayAttr>(
            "permutation");

        if (!perm || perm.size() != src.getRank() ||
            src.getRank() != dst.getRank())
          return failure();

        std::vector<bool> seen(dst.getRank(), false);
        for (int64_t i = 0; i < dst.getRank(); ++i) {
          int64_t d = perm[i];
          if (d < 0 || d >= src.getRank() || seen[d] ||
              dst.getDimSize(i) != src.getDimSize(d))
            return failure();
          seen[d] = true;
        }

        target = "stablehlo.transpose";
        attrName = "permutation";
        attr = perm;

      } else {
        auto dimensions =
            op->getAttrOfType<DenseI64ArrayAttr>(
                "dimensions");

        if (!dimensions ||
            src.getRank() + dimensions.size() != dst.getRank())
          return failure();

        std::vector<bool> added(dst.getRank(), false);
        for (int64_t d : dimensions.asArrayRef()) {
          if (d < 0 || d >= dst.getRank() || added[d])
            return failure();
          added[d] = true;
        }

        SmallVector<int64_t> mapping;
        for (int64_t i = 0; i < dst.getRank(); ++i)
          if (!added[i])
            mapping.push_back(i);

        for (int64_t i = 0; i < src.getRank(); ++i)
          if (src.getDimSize(i) != dst.getDimSize(mapping[i]))
            return failure();

        target = "stablehlo.broadcast_in_dim";
        attrName = "broadcast_dimensions";
        attr = rewriter.getDenseI64ArrayAttr(mapping);
      }
    }

    OperationState state(op->getLoc(), target);
    state.addOperands({input});
    state.addTypes({dst});

    if (attr)
      state.addAttribute(attrName, attr);

    Operation *replacement = rewriter.create(state);
    rewriter.replaceOp(op, replacement->getResults());
    return success();
  }
};

struct V8Pass
    : PassWrapper<V8Pass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(V8Pass)

  StringRef getArgument() const final {
    return "v8-tensor-to-stablehlo";
  }

  StringRef getDescription() const final {
    return "Convert static Tensor/Linalg shape operations "
           "to StableHLO";
  }

  void getDependentDialects(
      DialectRegistry &registry) const override {
    registry.insert<stablehlo::StablehloDialect>();
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<V8Pattern>(&getContext());

    if (failed(applyPatternsGreedily(
            getOperation(), std::move(patterns)))) {
      signalPassFailure();
      return;
    }

    // Remove unused tensor.empty operations.
    SmallVector<Operation *> unused;
    getOperation().walk([&](Operation *op) {
      if (op->getName().getStringRef() == "tensor.empty" &&
          op->getNumResults() == 1 &&
          op->getResult(0).use_empty())
        unused.push_back(op);
    });

    for (Operation *op : unused)
      op->erase();

    // Do not silently accept incomplete conversion.
    bool incomplete = false;
    getOperation().walk([&](Operation *op) {
      StringRef name = op->getName().getStringRef();
      if (name.starts_with("tensor.") ||
          name.starts_with("linalg.")) {
        op->emitError("unsupported V8 conversion: ") << name;
        incomplete = true;
      }
    });

    if (incomplete)
      signalPassFailure();
  }
};

PassRegistration<V8Pass> registration;

} // namespace
