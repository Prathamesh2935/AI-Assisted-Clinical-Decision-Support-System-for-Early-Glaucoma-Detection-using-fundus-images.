import { Component } from "react";
import { AlertTriangle, RefreshCw } from "lucide-react";

export default class ErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { error: null };
  }

  static getDerivedStateFromError(error) {
    return { error };
  }

  render() {
    if (!this.state.error) {
      return this.props.children;
    }

    return (
      <main className="flex min-h-screen items-center justify-center bg-slate-50 p-6">
        <section className="clinical-panel max-w-lg p-8 text-center">
          <span className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-red-50 text-red-600">
            <AlertTriangle className="h-6 w-6" aria-hidden="true" />
          </span>
          <h1 className="mt-5 text-xl font-bold text-slate-950">
            The dashboard could not be displayed
          </h1>
          <p className="mt-2 text-sm leading-6 text-slate-600">
            Reload the application. If the problem continues, verify that the
            frontend and backend versions are compatible.
          </p>
          <button
            type="button"
            className="clinical-button-primary mt-6"
            onClick={() => window.location.reload()}
          >
            <RefreshCw className="h-4 w-4" aria-hidden="true" />
            Reload dashboard
          </button>
        </section>
      </main>
    );
  }
}
