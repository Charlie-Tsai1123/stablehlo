#include <vector>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/APInt.h"
#include <iterator>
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


// Lower only fully overwritten, static identity-indexed pointwise tensors.
// A destination that is read by the scalar region is intentionally rejected.
struct V8ElementwisePattern : RewritePattern {
  explicit V8ElementwisePattern(MLIRContext *ctx)
      : RewritePattern(MatchAnyOpTypeTag{}, 1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op,
                                 PatternRewriter &rewriter) const override {
    if (op->getNumResults() != 1)
      return failure();
    auto dst = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    auto supported = [](Type t) {
      return isa<FloatType>(t) || t.isInteger(1) || t.isInteger(32) || t.isInteger(64);
    };
    if (!dst || !dst.hasStaticShape() || dst.getEncoding() || !supported(dst.getElementType()))
      return failure();
    if (isa<arith::ConstantOp>(op)) {
      auto dense = op->getAttrOfType<DenseElementsAttr>("value");
      if (!dense || dense.getType() != dst) return failure();
      OperationState state(op->getLoc(), "stablehlo.constant");
      state.addTypes({dst}); state.addAttribute("value", dense);
      rewriter.replaceOp(op, rewriter.create(state)->getResults());
      return success();
    }
    if (isa<linalg::FillOp>(op)) {
      if (op->getNumOperands() != 2 || op->getOperand(1).getType() != dst)
        return failure();
      auto constant = op->getOperand(0).getDefiningOp<arith::ConstantOp>();
      auto value = constant ? dyn_cast<TypedAttr>(constant.getValue()) : TypedAttr();
      if (!value || !isa<FloatAttr, IntegerAttr>(value) || value.getType() != dst.getElementType() ||
          dst.getNumElements() == 0)
        return failure();
      OperationState state(op->getLoc(), "stablehlo.constant");
      state.addTypes({dst});
      Attribute scalar = value;
      state.addAttribute("value", DenseElementsAttr::get(dst, ArrayRef<Attribute>{scalar}));
      rewriter.replaceOp(op, rewriter.create(state)->getResults());
      return success();
    }
    auto generic = dyn_cast<linalg::GenericOp>(op);
    if (!generic || generic.getNumDpsInits() != 1 ||
        generic.getNumDpsInputs() < 1 || generic.getNumDpsInputs() > 3 ||
        generic.getNumLoops() != dst.getRank() ||
        generic.getNumParallelLoops() != dst.getRank())
      return failure();
    for (AffineMap map : generic.getIndexingMapsArray())
      if (!map.isIdentity() || map.getNumDims() != dst.getRank())
        return failure();
    for (Value v : op->getOperands()) {
      auto ty = dyn_cast<RankedTensorType>(v.getType());
      if (!ty || ty.getShape() != dst.getShape() || ty.getEncoding() ||
          !supported(ty.getElementType()))
        return failure();
    }
    if (op->getOperand(generic.getNumDpsInputs()).getType() != dst ||
        !llvm::hasSingleElement(op->getRegion(0)))
      return failure();
    Block &body = op->getRegion(0).front();
    if (body.getNumArguments() != op->getNumOperands() ||
        std::distance(body.begin(), body.end()) != 2 ||
        !body.getArguments().back().use_empty())
      return failure();
    Operation &scalar = body.front();
    StringRef name = scalar.getName().getStringRef();
    StringRef target;
    unsigned arity = 1;
    Attribute comparisonDirection, comparisonType;
    if (name == "arith.cmpi") {
      arity = 2;
      auto pred = cast<arith::CmpIOp>(&scalar).getPredicate();
      using D = stablehlo::ComparisonDirection;
      if (pred != arith::CmpIPredicate::sle && pred != arith::CmpIPredicate::ne) return failure();
      comparisonDirection = stablehlo::ComparisonDirectionAttr::get(op->getContext(), pred == arith::CmpIPredicate::sle ? D::LE : D::NE);
      comparisonType = stablehlo::ComparisonTypeAttr::get(op->getContext(), stablehlo::ComparisonType::SIGNED);
      target = "stablehlo.compare";
    } else if (name == "arith.select") { arity = 3; target = "stablehlo.select"; }
    else if (name == "arith.andi" && dst.getElementType().isInteger(1)) { arity = 2; target = "stablehlo.and"; }
    else if (name == "arith.extsi" && scalar.getOperand(0).getType().isInteger(32) && dst.getElementType().isInteger(64))
      target = "stablehlo.convert";
    else if (name == "arith.sitofp" && scalar.getOperand(0).getType().isInteger(32) && dst.getElementType().isF32())
      target = "stablehlo.convert";
    else if (name == "arith.extf" || name == "arith.truncf")
      target = "stablehlo.convert";
    else if (name == "arith.negf") target = "stablehlo.negate";
    else if (name == "math.exp") target = "stablehlo.exponential";
    else if (name == "math.sin") target = "stablehlo.sine";
    else if (name == "math.cos") target = "stablehlo.cosine";
    else if (name == "math.rsqrt") target = "stablehlo.rsqrt";
    else {
      arity = 2;
      if (name == "arith.addf") target = "stablehlo.add";
      else if (name == "arith.subf") target = "stablehlo.subtract";
      else if (name == "arith.mulf") target = "stablehlo.multiply";
      else if (name == "arith.divf") target = "stablehlo.divide";
      else return failure();
    }
    // Do not discard non-default rounding or fast-math settings.
    for (NamedAttribute attr : scalar.getAttrs()) {
      if (name == "arith.cmpi" && attr.getName().getValue() == "predicate") continue;
      if (attr.getName().getValue() != "fastmath")
        return failure();
      auto flags = dyn_cast<arith::FastMathFlagsAttr>(attr.getValue());
      if (!flags || flags.getValue() != arith::FastMathFlags::none)
        return failure();
    }
    if (scalar.getNumOperands() != arity || scalar.getNumResults() != 1 ||
        scalar.getNumRegions() != 0)
      return failure();
    auto yield = dyn_cast<linalg::YieldOp>(body.getTerminator());
    if (!yield || yield->getNumOperands() != 1 ||
        yield->getOperand(0) != scalar.getResult(0))
      return failure();
    SmallVector<Value> inputs;
    for (Value v : scalar.getOperands()) {
      auto arg = dyn_cast<BlockArgument>(v);
      if (!arg || arg.getOwner() != &body ||
          arg.getArgNumber() >= generic.getNumDpsInputs())
        return failure();
      inputs.push_back(op->getOperand(arg.getArgNumber()));
    }
    OperationState state(op->getLoc(), target);
    state.addOperands(inputs);
    state.addTypes({dst});
    if (comparisonDirection) {
      state.addAttribute("comparison_direction", comparisonDirection);
      state.addAttribute("compare_type", comparisonType);
    }
    rewriter.replaceOp(op, rewriter.create(state)->getResults());
    return success();
  }
};

// Static single-input FP sum with a splat initial value. The StableHLO
// reducer uses rank-zero tensors, not Linalg's scalar block arguments.
struct V8ReductionPattern : RewritePattern {
  explicit V8ReductionPattern(MLIRContext *ctx)
      : RewritePattern(MatchAnyOpTypeTag{}, 1, ctx) {}
  LogicalResult matchAndRewrite(Operation *op, PatternRewriter &rewriter) const override {
    if (!isa<linalg::ReduceOp>(op) || op->getNumOperands() != 2 || op->getNumResults() != 1 ||
        !llvm::hasSingleElement(op->getRegion(0))) return failure();
    auto src = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
    auto dst = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    auto dims = op->getAttrOfType<DenseI64ArrayAttr>("dimensions");
    if (!src || !dst || !src.hasStaticShape() || !dst.hasStaticShape() || src.getEncoding() || dst.getEncoding() ||
        !isa<FloatType>(src.getElementType()) || src.getElementType() != dst.getElementType() ||
        op->getOperand(1).getType() != dst || !dims || dims.size() != 1 ||
        dims[0] < 0 || dims[0] >= src.getRank()) return failure();
    SmallVector<int64_t> expected;
    for (int64_t i = 0; i < src.getRank(); ++i) if (i != dims[0]) expected.push_back(src.getDimSize(i));
    if (dst.getShape() != ArrayRef<int64_t>(expected)) return failure();
    Block &b = op->getRegion(0).front();
    if (b.getNumArguments() != 2 || std::distance(b.begin(), b.end()) != 2) return failure();
    Operation *add = &b.front();
    bool maxNum = isa<arith::MaxNumFOp>(add);
    if (!maxNum && !isa<arith::AddFOp>(add)) return failure();
    auto yield = dyn_cast<linalg::YieldOp>(b.getTerminator());
    if (!yield || add->getOperand(0) != b.getArgument(0) || add->getOperand(1) != b.getArgument(1) ||
        yield->getNumOperands() != 1 || yield->getOperand(0) != add->getResult(0)) return failure();
    for (NamedAttribute attr : add->getAttrs()) {
      if (attr.getName().getValue() != "fastmath") return failure();
      auto flags = dyn_cast<arith::FastMathFlagsAttr>(attr.getValue());
      if (!flags || flags.getValue() != arith::FastMathFlags::none) return failure();
    }
    // The fill can be converted before or after this pattern is visited.
    Operation *init = op->getOperand(1).getDefiningOp();
    if (!init) return failure();
    FloatAttr initial;
    if (isa<linalg::FillOp>(init) && init->getNumOperands() == 2) {
      auto c = init->getOperand(0).getDefiningOp<arith::ConstantOp>();
      if (c) initial = dyn_cast<FloatAttr>(c.getValue());
    } else if (init->getName().getStringRef() == "stablehlo.constant" || isa<arith::ConstantOp>(init)) {
      auto dense = init->getAttrOfType<DenseElementsAttr>("value");
      if (dense && dense.isSplat()) initial = dyn_cast<FloatAttr>(dense.getSplatValue<Attribute>());
    }
    if (!initial || initial.getType() != src.getElementType() ||
        (maxNum ? (!initial.getValue().isInfinity() || !initial.getValue().isNegative())
                : (!initial.getValue().isZero() || initial.getValue().isNegative()))) return failure();
    Location loc = op->getLoc();
    auto scalar = RankedTensorType::get({}, src.getElementType());
    OperationState cs(loc, "stablehlo.constant");
    cs.addTypes({scalar});
    Attribute attr = initial;
    cs.addAttribute("value", DenseElementsAttr::get(scalar, ArrayRef<Attribute>{attr}));
    Value z = rewriter.create(cs)->getResult(0);
    OperationState state(loc, "stablehlo.reduce");
    state.addOperands({op->getOperand(0), z});
    state.addTypes({dst});
    state.addAttribute("dimensions", dims);
    auto *body = new Block();
    state.addRegion()->push_back(body);
    body->addArgument(scalar, loc);
    body->addArgument(scalar, loc);
    OpBuilder builder(rewriter.getContext());
    builder.setInsertionPointToEnd(body);
    Value lhs = body->getArgument(0), rhs = body->getArgument(1);
    auto binary = [&](StringRef name, Value a, Value b) {
      OperationState op(loc, name); op.addOperands({a, b}); op.addTypes({scalar});
      return builder.create(op)->getResult(0);
    };
    Value result = binary(maxNum ? "stablehlo.maximum" : "stablehlo.add", lhs, rhs);
    if (maxNum) {
      // maxnumf ignores a single NaN; StableHLO maximum propagates it.
      // Keep numeric semantics rather than silently assuming finite inputs.
      auto predTy = RankedTensorType::get({}, builder.getI1Type());
      auto isNan = [&](Value v) {
        OperationState op(loc, "stablehlo.compare");
        op.addOperands({v, v}); op.addTypes({predTy});
        op.addAttribute("comparison_direction", stablehlo::ComparisonDirectionAttr::get(builder.getContext(), stablehlo::ComparisonDirection::NE));
        op.addAttribute("compare_type", stablehlo::ComparisonTypeAttr::get(builder.getContext(), stablehlo::ComparisonType::FLOAT));
        return builder.create(op)->getResult(0);
      };
      auto select = [&](Value p, Value a, Value b) {
        OperationState op(loc, "stablehlo.select"); op.addOperands({p, a, b}); op.addTypes({scalar});
        return builder.create(op)->getResult(0);
      };
      result = select(isNan(rhs), lhs, result);
      result = select(isNan(lhs), rhs, result);
    }
    OperationState ret(loc, "stablehlo.return");
    ret.addOperands({result});
    builder.create(ret);
    rewriter.replaceOp(op, rewriter.create(state)->getResults());
    return success();
  }
};

// Rank-reduced row gather. MLIR tensor.gather uses [N,1] coordinates;
// StableHLO gathers a [1,H] slice and collapses the first slice dimension.
struct V8EmbeddingGatherPattern : RewritePattern {
  explicit V8EmbeddingGatherPattern(MLIRContext *ctx)
      : RewritePattern("tensor.gather", 1, ctx) {}
  LogicalResult matchAndRewrite(Operation *op, PatternRewriter &rewriter) const override {
    if (op->getNumOperands() != 2 || op->getNumResults() != 1) return failure();
    auto table = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
    auto ids = dyn_cast<RankedTensorType>(op->getOperand(1).getType());
    auto dst = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    auto dims = op->getAttrOfType<DenseI64ArrayAttr>("gather_dims");
    auto func = op->getParentOfType<func::FuncOp>();
    if (!func || !func->getAttrOfType<UnitAttr>("tts.assume_valid_embedding_indices") ||
        !func->getAttrOfType<UnitAttr>("tts.assume_disjoint_args")) return failure();
    auto vocab = func->getAttrOfType<IntegerAttr>("tts.embedding_vocab_size");
    auto indexArg = func->getAttrOfType<IntegerAttr>("tts.embedding_index_arg");
    if (!table || !ids || !dst || !table.hasStaticShape() || !ids.hasStaticShape() || !dst.hasStaticShape() ||
        table.getEncoding() || ids.getEncoding() || dst.getEncoding() ||
        table.getRank() != 2 || ids.getRank() != 2 || dst.getRank() != 2 ||
        !ids.getElementType().isInteger(64) || !isa<FloatType>(table.getElementType()) ||
        table.getElementType() != dst.getElementType() || !dims || dims.size() != 1 || dims[0] != 0 ||
        table.getDimSize(0) <= 0 || table.getDimSize(1) <= 0 || ids.getDimSize(0) <= 0 || ids.getDimSize(1) != 1 ||
        dst.getDimSize(0) != ids.getDimSize(0) || dst.getDimSize(1) != table.getDimSize(1) ||
        !vocab || vocab.getInt() != table.getDimSize(0) || !indexArg) return failure();
    // Check that indices are the original token argument, reshaped only.
    Operation *reshape = op->getOperand(1).getDefiningOp();
    if (!reshape || reshape->getNumOperands() != 1 ||
        (reshape->getName().getStringRef() != "tensor.expand_shape" &&
         reshape->getName().getStringRef() != "stablehlo.reshape")) return failure();
    auto arg = dyn_cast<BlockArgument>(reshape->getOperand(0));
    if (!arg || arg.getOwner() != &func.getBody().front() || indexArg.getInt() != arg.getArgNumber()) return failure();
    OperationState state(op->getLoc(), "stablehlo.gather");
    state.addOperands(op->getOperands());
    state.addTypes({dst});
    state.addAttribute("dimension_numbers", stablehlo::GatherDimensionNumbersAttr::get(
        rewriter.getContext(), {1}, {0}, {}, {}, {0}, 1));
    state.addAttribute("slice_sizes", rewriter.getDenseI64ArrayAttr({1, table.getDimSize(1)}));
    state.addAttribute("indices_are_sorted", rewriter.getBoolAttr(false));
    rewriter.replaceOp(op, rewriter.create(state)->getResults());
    return success();
  }
};

// Static, rank-reduced flat gather. The coordinates must be an actual dense
// integer constant and every coordinate must be in bounds. No runtime
// contract is used to justify an arbitrary gather index.
struct V8StaticFlatGatherPattern : RewritePattern {
  explicit V8StaticFlatGatherPattern(MLIRContext *ctx)
      : RewritePattern("tensor.gather", 2, ctx) {}
  LogicalResult matchAndRewrite(Operation *op, PatternRewriter &rewriter) const override {
    if (op->getNumOperands()!=2 || op->getNumResults()!=1) return failure();
    auto src=dyn_cast<RankedTensorType>(op->getOperand(0).getType());
    auto ids=dyn_cast<RankedTensorType>(op->getOperand(1).getType());
    auto dst=dyn_cast<RankedTensorType>(op->getResult(0).getType());
    auto dims=op->getAttrOfType<DenseI64ArrayAttr>("gather_dims");
    auto *c=op->getOperand(1).getDefiningOp();
    if (!src || !ids || !dst || !src.hasStaticShape() || !ids.hasStaticShape() || !dst.hasStaticShape() ||
        src.getEncoding() || ids.getEncoding() || dst.getEncoding() || src.getRank()!=1 || ids.getRank()!=2 ||
        dst.getRank()!=1 || !ids.getElementType().isInteger(32) || !isa<FloatType>(src.getElementType()) ||
        src.getElementType()!=dst.getElementType() || src.getDimSize(0)<=0 || dst.getDimSize(0)<=0 ||
        ids.getDimSize(0)!=dst.getDimSize(0) || ids.getDimSize(1)!=1 || !dims || dims.size()!=1 || dims[0]!=0 ||
        !c || (c->getName().getStringRef()!="arith.constant" && c->getName().getStringRef()!="stablehlo.constant")) return failure();
    auto values=c->getAttrOfType<DenseIntElementsAttr>("value");
    if (!values || values.getType()!=ids) return failure();
    for (const llvm::APInt &v:values.getValues<llvm::APInt>())
      if (v.getSExtValue()<0 || v.getSExtValue()>=src.getDimSize(0)) return failure();
    OperationState state(op->getLoc(),"stablehlo.gather");
    state.addOperands(op->getOperands()); state.addTypes({dst});
    state.addAttribute("dimension_numbers",stablehlo::GatherDimensionNumbersAttr::get(
        rewriter.getContext(), {}, {0}, {}, {}, {0}, 1));
    state.addAttribute("slice_sizes",rewriter.getDenseI64ArrayAttr({1}));
    state.addAttribute("indices_are_sorted",rewriter.getBoolAttr(false));
    rewriter.replaceOp(op,rewriter.create(state)->getResults()); return success();
  }
};

// Masked gathers are emitted with safe coordinates and a tensor select.
struct V8TensorSelectPattern : RewritePattern {
  explicit V8TensorSelectPattern(MLIRContext *ctx)
      : RewritePattern("arith.select", 1, ctx) {}
  LogicalResult matchAndRewrite(Operation *op, PatternRewriter &rewriter) const override {
    if (op->getNumOperands()!=3 || op->getNumResults()!=1) return failure();
    auto dst=dyn_cast<RankedTensorType>(op->getResult(0).getType());
    auto mask=dyn_cast<RankedTensorType>(op->getOperand(0).getType());
    if (!dst || !mask || !dst.hasStaticShape() || !mask.hasStaticShape() || dst.getEncoding() || mask.getEncoding() ||
        !isa<FloatType>(dst.getElementType()) || !mask.getElementType().isInteger(1) || mask.getShape()!=dst.getShape() ||
        op->getOperand(1).getType()!=dst || op->getOperand(2).getType()!=dst) return failure();
    OperationState state(op->getLoc(),"stablehlo.select");
    state.addOperands(op->getOperands()); state.addTypes({dst});
    rewriter.replaceOp(op,rewriter.create(state)->getResults()); return success();
  }
};

struct V8Pass
    : PassWrapper<V8Pass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(V8Pass)

  StringRef getArgument() const final {
    return "v8-tensor-to-stablehlo";
  }

  StringRef getDescription() const final {
    return "Convert static Tensor/Linalg shape and pointwise operations "
           "to StableHLO";
  }

  void getDependentDialects(
      DialectRegistry &registry) const override {
    registry.insert<stablehlo::StablehloDialect>();
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<V8Pattern, V8ElementwisePattern, V8ReductionPattern, V8EmbeddingGatherPattern, V8StaticFlatGatherPattern, V8TensorSelectPattern>(&getContext());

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
          name.starts_with("linalg.") || name.starts_with("scf.") ||
          name.starts_with("tt.") || name.starts_with("tts.") || name == "cf.assert" ||
          name == "builtin.unrealized_conversion_cast") {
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
