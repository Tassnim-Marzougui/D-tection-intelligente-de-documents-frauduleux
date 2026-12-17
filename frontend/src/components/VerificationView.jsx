import React, { useState, useRef } from "react";
import {
  UploadCloud,
  FileText,
  AlertTriangle,
  X,
  Scan,
  Shield,
  ArrowRight,
} from "lucide-react";
import { prepareFileForAnalysis, validateFile } from "../utils/pdfHelper";
import { predictDocument } from "../utils/api";

const DOC_TYPES = [
  { id: "id_passport", label: "Identity Card / Passport" },
  { id: "bank_statement", label: "Bank Account Statement" },
  { id: "invoice_receipt", label: "Invoice / Billing Receipt" },
  { id: "tax_form", label: "Tax Assessment Form" },
  { id: "legal_contract", label: "Legal Contract / Agreement" },
  { id: "other", label: "Other Official Certificate" },
];

export default function VerificationView({
  onAnalysisSuccess,
  _health,
  currentResult,
  onNavigate,
}) {
  const [dragActive, setDragActive] = useState(false);
  const [selectedDocType, setSelectedDocType] = useState(DOC_TYPES[0].id);
  const [fileData, setFileData] = useState(null);
  const [isPreparing, setIsPreparing] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [analysisStep, setAnalysisStep] = useState("");
  const [error, setError] = useState(null);

  const fileInputRef = useRef(null);

  const handleFiles = async (files) => {
    if (!files || files.length === 0) return;
    const rawFile = files[0];
    setError(null);

    const check = validateFile(rawFile);
    if (!check.valid) {
      setError(check.error);
      return;
    }

    setIsPreparing(true);
    try {
      const prepared = await prepareFileForAnalysis(rawFile);
      setFileData(prepared);
    } catch (err) {
      setError(err.message || "Failed to process document");
      setFileData(null);
    } finally {
      setIsPreparing(false);
    }
  };

  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFiles(e.dataTransfer.files);
    }
  };

  const clearSelection = () => {
    setFileData(null);
    setError(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const runAnalysis = async () => {
    if (!fileData || isAnalyzing) return;
    setIsAnalyzing(true);
    setError(null);

    try {
      setAnalysisStep("Extracting high-resolution document grid...");
      await new Promise((r) => setTimeout(r, 200));

      setAnalysisStep("Computing 224x224 patch embeddings with ResNet-50 ONNX...");

      const docTypeObj = DOC_TYPES.find((d) => d.id === selectedDocType);
      const res = await predictDocument(
        fileData.processedFile,
        fileData.originalName
      );

      setAnalysisStep("Aggregating spatial anomaly probabilities...");
      await new Promise((r) => setTimeout(r, 150));

      // Pass result and document metadata to parent
      if (onAnalysisSuccess) {
        onAnalysisSuccess({
          ...res,
          documentType: docTypeObj ? docTypeObj.label : "Official Document",
          previewUrl: fileData.previewUrl,
          fileSize: fileData.processedFile.size,
        });
      }
    } catch (err) {
      setError(err.message || "AI Analysis failed. Please check backend connection.");
    } finally {
      setIsAnalyzing(false);
      setAnalysisStep("");
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "24px", padding: "28px" }}>
      {/* Header Info */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: "12px",
        }}
      >
        <div>
          <h2 style={{ fontSize: "20px", fontWeight: 700, color: "#FFFFFF" }}>
            Submit Document for AI Forensics
          </h2>
          <p style={{ fontSize: "13px", color: "var(--text-secondary)", marginTop: "2px" }}>
            Deep patch-level forgery detection against copy-move, text alteration, and splicing attacks.
          </p>
        </div>

        {currentResult && (
          <button
            onClick={() => onNavigate("results")}
            style={{
              display: "flex",
              alignItems: "center",
              gap: "6px",
              padding: "7px 14px",
              borderRadius: "var(--radius-sm)",
              backgroundColor: "var(--bg-card)",
              border: "1px solid var(--border-active)",
              color: "var(--color-primary)",
              fontSize: "12.5px",
              fontWeight: 500,
              cursor: "pointer",
            }}
          >
            <span>View previous result</span>
            <ArrowRight size={14} />
          </button>
        )}
      </div>

      {/* Error Alert */}
      {error && (
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            padding: "12px 18px",
            borderRadius: "var(--radius-sm)",
            backgroundColor: "var(--color-danger-subtle)",
            border: "1px solid var(--color-danger-border)",
            color: "#FCA5A5",
            fontSize: "13px",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
            <AlertTriangle size={18} color="var(--color-danger)" />
            <span>{error}</span>
          </div>
          <button
            onClick={() => setError(null)}
            style={{
              background: "transparent",
              border: "none",
              color: "#FCA5A5",
              cursor: "pointer",
            }}
          >
            <X size={16} />
          </button>
        </div>
      )}

      {/* Main Upload & Parameters Grid */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: fileData ? "1.2fr 1fr" : "1fr",
          gap: "24px",
        }}
      >
        {/* Left Column: Upload Dropzone & Document Settings */}
        <div style={{ display: "flex", flexDirection: "column", gap: "20px" }}>
          {/* Document Type Selection */}
          <div
            style={{
              backgroundColor: "var(--bg-card)",
              border: "1px solid var(--border-subtle)",
              borderRadius: "var(--radius-md)",
              padding: "18px 20px",
            }}
          >
            <label
              style={{
                display: "block",
                fontSize: "13px",
                fontWeight: 600,
                color: "#FFFFFF",
                marginBottom: "8px",
              }}
            >
              Document Classification Profile
            </label>
            <p style={{ fontSize: "12px", color: "var(--text-muted)", marginBottom: "12px" }}>
              Select target template to optimize patch inspection priors.
            </p>

            <div
              style={{
                display: "grid",
                gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))",
                gap: "8px",
              }}
            >
              {DOC_TYPES.map((d) => {
                const isSelected = selectedDocType === d.id;
                return (
                  <button
                    key={d.id}
                    onClick={() => setSelectedDocType(d.id)}
                    type="button"
                    style={{
                      textAlign: "left",
                      padding: "9px 12px",
                      borderRadius: "var(--radius-sm)",
                      border: isSelected
                        ? "1px solid var(--color-primary)"
                        : "1px solid var(--border-subtle)",
                      backgroundColor: isSelected
                        ? "var(--color-primary-subtle)"
                        : "var(--bg-card-subtle)",
                      color: isSelected ? "#FFFFFF" : "var(--text-secondary)",
                      fontSize: "12.5px",
                      fontWeight: isSelected ? 600 : 400,
                      cursor: "pointer",
                      transition: "all var(--transition-fast)",
                    }}
                  >
                    {d.label}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Drag & Drop Zone */}
          {!fileData && (
            <div
              onDragEnter={handleDrag}
              onDragLeave={handleDrag}
              onDragOver={handleDrag}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
              style={{
                border: dragActive
                  ? "2px dashed var(--color-primary)"
                  : "2px dashed var(--border-active)",
                borderRadius: "var(--radius-lg)",
                backgroundColor: dragActive
                  ? "var(--color-primary-subtle)"
                  : "var(--bg-card)",
                padding: "50px 30px",
                textAlign: "center",
                cursor: "pointer",
                transition: "all var(--transition-fast)",
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                justifyContent: "center",
                minHeight: "260px",
              }}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept="image/png,image/jpeg,image/jpg,image/webp,application/pdf"
                style={{ display: "none" }}
                onChange={(e) => handleFiles(e.target.files)}
              />

              <div
                style={{
                  width: "56px",
                  height: "56px",
                  borderRadius: "14px",
                  backgroundColor: "var(--color-primary-subtle)",
                  border: "1px solid var(--color-primary-border)",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  color: "var(--color-primary)",
                  marginBottom: "16px",
                  boxShadow: "var(--shadow-glow-blue)",
                }}
              >
                <UploadCloud size={28} />
              </div>

              <div style={{ fontSize: "16px", fontWeight: 600, color: "#FFFFFF" }}>
                {isPreparing
                  ? "Preparing document for analysis..."
                  : "Drag & drop document here, or browse"}
              </div>

              <p
                style={{
                  fontSize: "12.5px",
                  color: "var(--text-muted)",
                  marginTop: "6px",
                  maxWidth: "380px",
                }}
              >
                Supports official PDF documents (single-page rasterized), high-resolution PNG, and JPG images (up to 20MB).
              </p>

              <div
                style={{
                  marginTop: "20px",
                  display: "flex",
                  gap: "10px",
                  fontSize: "11px",
                  color: "var(--text-secondary)",
                }}
              >
                <span style={{ padding: "3px 8px", backgroundColor: "var(--bg-card-subtle)", borderRadius: "4px" }}>
                  PDF
                </span>
                <span style={{ padding: "3px 8px", backgroundColor: "var(--bg-card-subtle)", borderRadius: "4px" }}>
                  PNG
                </span>
                <span style={{ padding: "3px 8px", backgroundColor: "var(--bg-card-subtle)", borderRadius: "4px" }}>
                  JPG / JPEG
                </span>
              </div>
            </div>
          )}

          {/* When file is loaded: File Info & Controls */}
          {fileData && (
            <div
              style={{
                backgroundColor: "var(--bg-card)",
                border: "1px solid var(--border-subtle)",
                borderRadius: "var(--radius-md)",
                padding: "20px",
                display: "flex",
                flexDirection: "column",
                gap: "16px",
              }}
            >
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "flex-start",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: "12px" }}>
                  <div
                    style={{
                      width: "42px",
                      height: "42px",
                      borderRadius: "10px",
                      backgroundColor: "var(--color-primary-subtle)",
                      border: "1px solid var(--color-primary-border)",
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "center",
                      color: "var(--color-primary)",
                    }}
                  >
                    <FileText size={22} />
                  </div>
                  <div>
                    <div style={{ fontSize: "14px", fontWeight: 600, color: "#FFFFFF" }}>
                      {fileData.originalName}
                    </div>
                    <div style={{ fontSize: "12px", color: "var(--text-muted)", marginTop: "2px" }}>
                      {fileData.width} × {fileData.height} px ·{" "}
                      {(fileData.processedFile.size / 1024).toFixed(1)} KB
                      {fileData.isPdf && " · Rasterized PDF Page 1"}
                    </div>
                  </div>
                </div>

                <button
                  onClick={clearSelection}
                  disabled={isAnalyzing}
                  title="Remove and select another document"
                  style={{
                    background: "transparent",
                    border: "none",
                    color: "var(--text-muted)",
                    cursor: isAnalyzing ? "not-allowed" : "pointer",
                    padding: "6px",
                  }}
                >
                  <X size={18} />
                </button>
              </div>

              {/* Action Button */}
              <button
                onClick={runAnalysis}
                disabled={isAnalyzing}
                style={{
                  width: "100%",
                  padding: "12px",
                  borderRadius: "var(--radius-sm)",
                  backgroundColor: isAnalyzing
                    ? "var(--border-active)"
                    : "var(--color-primary)",
                  color: "#FFFFFF",
                  border: "none",
                  fontSize: "14px",
                  fontWeight: 600,
                  cursor: isAnalyzing ? "not-allowed" : "pointer",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  gap: "10px",
                  boxShadow: isAnalyzing ? "none" : "var(--shadow-glow-blue)",
                  transition: "background var(--transition-fast)",
                }}
                onMouseEnter={(e) => {
                  if (!isAnalyzing) e.currentTarget.style.backgroundColor = "var(--color-primary-hover)";
                }}
                onMouseLeave={(e) => {
                  if (!isAnalyzing) e.currentTarget.style.backgroundColor = "var(--color-primary)";
                }}
              >
                {isAnalyzing ? (
                  <>
                    <Scan className="pulse-radar" size={18} />
                    <span>Analyzing Document...</span>
                  </>
                ) : (
                  <>
                    <Shield size={18} />
                    <span>Analyze Document</span>
                  </>
                )}
              </button>

              {isAnalyzing && (
                <div style={{ textAlign: "center", fontSize: "12px", color: "var(--color-primary)" }}>
                  {analysisStep || "Running ONNX ResNet-50 patch inference..."}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Right Column: High-Tech Document Preview & Laser Scanner */}
        {fileData && (
          <div
            style={{
              backgroundColor: "var(--bg-card)",
              border: "1px solid var(--border-subtle)",
              borderRadius: "var(--radius-md)",
              padding: "20px",
              display: "flex",
              flexDirection: "column",
            }}
          >
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                marginBottom: "14px",
              }}
            >
              <span style={{ fontSize: "13px", fontWeight: 600, color: "#FFFFFF" }}>
                Pre-Scan Forensic Preview
              </span>
              <span
                style={{
                  fontSize: "11px",
                  color: "var(--text-muted)",
                  padding: "2px 8px",
                  backgroundColor: "var(--bg-card-subtle)",
                  borderRadius: "4px",
                }}
              >
                Native Resolution
              </span>
            </div>

            {/* Document Frame */}
            <div
              style={{
                position: "relative",
                width: "100%",
                maxHeight: "520px",
                backgroundColor: "#060A12",
                borderRadius: "var(--radius-sm)",
                border: "1px solid var(--border-active)",
                overflow: "hidden",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
              }}
            >
              <img
                src={fileData.previewUrl}
                alt="Document pre-inspection"
                style={{
                  maxWidth: "100%",
                  maxHeight: "520px",
                  objectFit: "contain",
                  display: "block",
                }}
              />

              {/* Scanning Laser Beam during Inference */}
              {isAnalyzing && (
                <>
                  <div className="scanner-line" />
                  <div
                    style={{
                      position: "absolute",
                      inset: 0,
                      backgroundColor: "rgba(52, 120, 246, 0.08)",
                      pointerEvents: "none",
                    }}
                  />
                  <div
                    style={{
                      position: "absolute",
                      bottom: "16px",
                      left: "50%",
                      transform: "translateX(-50%)",
                      backgroundColor: "rgba(11, 18, 32, 0.85)",
                      border: "1px solid var(--border-focus)",
                      padding: "6px 14px",
                      borderRadius: "20px",
                      fontSize: "11.5px",
                      color: "#FFFFFF",
                      display: "flex",
                      alignItems: "center",
                      gap: "8px",
                      whiteSpace: "nowrap",
                      backdropFilter: "blur(6px)",
                    }}
                  >
                    <span
                      style={{
                        width: "8px",
                        height: "8px",
                        borderRadius: "50%",
                        backgroundColor: "var(--color-primary)",
                      }}
                      className="pulse-radar"
                    />
                    <span>AI Patch Scan in Progress...</span>
                  </div>
                </>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
